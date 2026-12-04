"""Build the shared cohort and run the two one-dimensional discovery paradigms."""
import argparse
from collections import Counter
from functools import lru_cache
import hashlib
import json
import math
from time import perf_counter
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F
from torch.nn.utils.rnn import pad_sequence

from .codecs import BOS, EOS, NAMES, PAD, build_codecs, validate_gre
from .model import EquationModel
from .observations import FRAMES, coefficient_error, read_observation, structure, terms
from math_tokenizer.eqgpt.latex_codec import structure_to_latex


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def save(path, data):
    temp = path.with_suffix('.tmp')
    temp.write_text(json.dumps(data, indent=2, allow_nan=False) + '\n')
    temp.replace(path)


def prepare(args):
    document = json.loads(args.split.read_text())
    partitions = document['splits']
    supports = {k: {structure(tuple(row['gre_ids'])) for row in rows} for k, rows in partitions.items()}
    if set(partitions) != {'train', 'validation', 'test'} or any(
            supports[a] & supports[b] for a, b in (('train', 'validation'), ('train', 'test'), ('validation', 'test'))):
        raise ValueError('Canonical structure leakage or missing partitions')
    corpus = [tuple(row['gre_ids']) for row in partitions['train']]
    # Optional handbook enrichment is held out by structure before either vocabulary fitting or pretraining.
    if args.formulas:
        held = supports['validation'] | supports['test']
        for line in args.formulas.read_text().splitlines():
            gre = tuple(json.loads(line)['gre_ids'])
            try:
                validate_gre(gre)
            except (ValueError, KeyError):
                continue
            if structure(gre) not in held:
                corpus.append(gre)
    corpus = list(dict.fromkeys(corpus))
    texts = [structure_to_latex(gre) for gre in corpus]
    codecs = build_codecs(texts, args.capacity, args.out)
    coverage = {}
    common = {k: [] for k in partitions}
    for split, rows in partitions.items():
        coverage[split] = {name: [] for name in NAMES}
        for row in rows:
            gre = row['gre_ids']
            accepted = True
            for name, codec in codecs.items():
                try:
                    seq = codec.encode(gre)
                    valid = codec.decode(seq) == gre and len(seq) <= args.positions
                except (ValueError, KeyError, RecursionError):
                    valid = False
                if valid:
                    coverage[split][name].append(row['id'])
                accepted &= valid
            if accepted:
                common[split].append(row)
    for gre in corpus:
        for codec in codecs.values():
            encoded = codec.encode(gre)
            if len(encoded) > args.positions or codec.decode(encoded) != list(gre):
                raise ValueError(f'Pretraining corpus outside shared codec support: {codec.name}, {gre}')
    ids = {}
    for split, rows in common.items():
        if args.smoke:
            rows = sorted(rows, key=lambda row: (len(row['gre_ids']), row['id']))
            rows = rows[:{'train': 12, 'validation': 2, 'test': 3}[split]]
        ids[split] = [(row, i) for row in rows for i in
                      range(min(2, len(row['simulation_ids'])) if args.smoke else len(row['simulation_ids']))]
        if not ids[split]:
            raise ValueError(f'No common examples for {split}')
    return codecs, corpus, ids, dict(
        canonical_structure_overlap=0, formula_count=len(corpus), formula_sha256=digest(corpus),
        split_sha256=digest(document), dataset_revision=document['revision'],
        original_system_counts={k: len(v) for k, v in partitions.items()},
        common_system_counts={k: len(v) for k, v in common.items()},
        representable_system_counts={k: {name: len(rows) for name, rows in per_codec.items()}
                                     for k, per_codec in coverage.items()},
        omitted_system_ids={k: {name: sorted({row['id'] for row in partitions[k]} - set(rows))
                                for name, rows in per_codec.items()} for k, per_codec in coverage.items()},
        selected_observation_ids={k: [[row['id'], row['simulation_ids'][i]] for row, i in rows]
                                  for k, rows in ids.items()},
    )


def make_model(args, size, mode):
    torch.manual_seed(args.seed)
    model = EquationModel(args.width, args.layers, args.positions, size,
                          args.backbone if mode == 1 else None, FRAMES, True)
    # The legacy trajectory model exposes a separate coefficient head.
    # Both modes in this benchmark fit coefficients with the same numerical scorer.
    if mode == 1:
        del model.coefficients
    return model.to(args.device)


def update(model, optimizer, sequences, device, vocabulary, features=None):
    model.train()
    ids = pad_sequence([torch.tensor(seq) for seq in sequences], batch_first=True).to(device)
    memory = model.encode(features) if features is not None else None
    logits = model.decode(ids[:, :-1], memory)[0][:, :, :vocabulary]
    logits[:, :, [PAD, BOS]] = -torch.inf
    # Each equation has equal weight regardless of segmentation length.
    labels = ids[:, 1:]
    losses = F.cross_entropy(logits.transpose(1, 2), labels, ignore_index=PAD, reduction='none')
    loss = (losses.sum(1) / labels.ne(PAD).sum(1)).mean()
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    optimizer.step()
    if not torch.isfinite(loss):
        raise RuntimeError('Nonfinite training loss')
    return float(loss.detach())


def scheduled_batches(count, batch, steps, seed):
    rng = np.random.default_rng(seed)
    result = []
    while len(result) < steps:
        order = rng.permutation(count)
        result.extend(order[start:start + batch].tolist() for start in range(0, count, batch))
    return result[:steps]


@torch.inference_mode()
def generate(model, codec, device, count, limit, seed, memory=None):
    model.eval()
    rng = torch.Generator(device=device).manual_seed(seed)
    ids = torch.full((count, 1), BOS, dtype=torch.long, device=device)
    finished = torch.zeros(count, dtype=torch.bool, device=device)
    scores = torch.zeros(count, device=device)
    if memory is not None:
        memory = memory.expand(count, -1, -1)
    for _ in range(limit - 1):
        logits = model.decode(ids, memory)[0][:, -1, :codec.size]
        logits[:, [PAD, BOS]] = -torch.inf
        logp = logits.log_softmax(-1)
        next_id = torch.multinomial(logp.exp(), 1, generator=rng)
        scores += torch.where(finished, 0.0, logp.gather(1, next_id).squeeze(1))
        next_id[finished] = PAD
        finished |= next_id.squeeze(1).eq(EOS)
        ids = torch.cat((ids, next_id), dim=1)
        if bool(finished.all()):
            break
    return [(tuple(token for token in seq if token != PAD), s / (len(seq) - seq.count(PAD) - 1))
            for seq, s in zip(ids.tolist(), scores.tolist(), strict=True)]


def evaluate_candidates(proposals, codec, obs):
    results = []
    seen = {}
    counts = Counter(proposed=len(proposals))
    for seq, logp in proposals:
        try:
            gre = tuple(codec.decode(seq))
            key = structure(gre)
        except (ValueError, KeyError, RecursionError):
            continue
        counts['parsed'] += 1
        # Deduplicate scored forms by expanded support plus raw term grouping,
        # so different coefficient parameterizations can still be compared.
        grouping = (key, tuple(sorted(terms(gre))))
        if grouping in seen:
            seen[grouping]['logp'] = max(seen[grouping]['logp'], logp)
            continue
        entry = dict(gre=gre, support=key, logp=logp)
        seen[grouping] = entry
        try:
            residual, coeffs = obs.fit(gre)
        except (ValueError, FloatingPointError, np.linalg.LinAlgError, KeyError, NameError):
            results.append(entry)
            continue
        counts['fitted'] += 1
        entry.update(residual=residual, score=residual + 1e-3 * len(key), coefficients=coeffs)
        results.append(entry)
    return results, counts


def outcomes(candidates, true_gre, true_coefficients, top_model_gre):
    truth = structure(true_gre)
    fitted = [c for c in candidates if 'score' in c]
    best = min(fitted, key=lambda c: c['score'], default=None)
    selected = set(best['support']) if best else set()
    same = selected == set(truth)
    error, complete = (coefficient_error(best['gre'], best['coefficients'], true_gre, true_coefficients)
                       if same else (None, False))
    hit = len(selected.intersection(truth))
    return dict(structure_recovered=same, candidate_hit=any(c['support'] == truth for c in candidates),
                model_first_recovered=bool(top_model_gre and structure(top_model_gre) == truth),
                term_precision=hit / len(selected) if selected else 0.0, term_recall=hit / len(truth),
                term_f1=2 * hit / (len(selected) + len(truth)),
                coefficient_relative_error=error, complete_recovered=complete, selected=best)


def learning_rates(steps, peak):
    warmup = max(1, math.ceil(0.05 * steps))
    rates = [peak * step / warmup for step in range(1, warmup + 1)]
    decay = steps - warmup
    rates.extend(peak * (0.1 + 0.9 * (1 + math.cos(math.pi * step / decay)) / 2)
                 for step in range(1, decay + 1))
    return rates


def feedback_sequences(candidates, codec, positions, limit):
    eligible = []
    supports = set()
    for candidate in sorted((c for c in candidates if 'score' in c), key=lambda c: c['score']):
        if candidate['support'] in supports:
            continue
        try:
            seq = codec.encode(candidate['gre'])
        except (ValueError, KeyError, RecursionError):
            continue
        if len(seq) <= positions:
            supports.add(candidate['support'])
            eligible.append(seq)
            if len(eligible) == limit:
                break
    return eligible


def benchmark(args):
    args.out.mkdir(parents=True, exist_ok=False)
    codecs, corpus, ids, data_audit = prepare(args)
    save(args.out / 'audit-data.json', data_audit)
    if args.audit_only:
        audit_observations(args, ids)
        return
    torch.set_num_threads(args.cpu_threads)

    @lru_cache(maxsize=128)
    def load(row_id, path, field, boundary, sim_id):
        return read_observation(args.cache, dict(path=path, field=field, boundary=boundary), sim_id)

    def observation(row, i):
        return load(row['id'], row['path'], row['field'], row['boundary'], row['simulation_ids'][i])

    audit_training = {}
    audit_evaluation = {}
    for mode in args.paradigms:
        examples = [tuple(r['gre_ids']) for r, _ in ids['train']] if mode == 1 else corpus
        steps = args.steps if args.epochs is None else args.epochs * math.ceil(len(examples) / args.batch)
        schedule = scheduled_batches(len(examples), args.batch, steps, args.seed)
        rates = learning_rates(steps, args.lr)
        features = ([torch.from_numpy(observation(r, i).features()) for r, i in ids['train']]
                    if mode == 1 else None)
        audit_training[mode] = dict(schedule_sha256=digest(schedule), formula_order_sha256=digest(examples),
                                    optimizer='AdamW', peak_learning_rate=args.lr, batch_size=args.batch,
                                    learning_rate_schedule_sha256=digest(rates), parameter_updates=steps,
                                    examples_seen=sum(map(len, schedule)), distinct_examples_seen=len({i for batch in schedule for i in batch}),
                                    seed=args.seed, parameter_counts={}, shared_shapes_sha256={},
                                    initialization_sha256={}, vocabulary_ids={}, target_tokens={}, padded_target_slots={},
                                    decoder_attention_pairs={}, training_seconds={})
        audit_evaluation[mode] = {}
        for name in NAMES:
            codec = codecs[name]
            folder = args.out / f'paradigm-{mode}' / name
            folder.mkdir(parents=True)
            model = make_model(args, max(c.size for c in codecs.values()), mode)
            named_shapes = [(key, list(value.shape)) for key, value in model.state_dict().items()]
            audit_training[mode]['shared_shapes_sha256'][name] = digest(named_shapes)
            init_digest = hashlib.sha256()
            for value in model.state_dict().values():
                init_digest.update(value.detach().cpu().numpy().tobytes())
            audit_training[mode]['initialization_sha256'][name] = init_digest.hexdigest()
            audit_training[mode]['vocabulary_ids'][name] = codec.size
            audit_training[mode]['parameter_counts'][name] = sum(p.numel() for p in model.parameters())
            optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
            encoded = [codec.encode(gre) for gre in examples]
            lengths = [len(seq) - 1 for seq in encoded]
            maxima = [max(lengths[i] for i in batch) for batch in schedule]
            audit_training[mode]['target_tokens'][name] = sum(lengths[i] for batch in schedule for i in batch)
            audit_training[mode]['padded_target_slots'][name] = sum(
                len(batch) * length for batch, length in zip(schedule, maxima, strict=True))
            audit_training[mode]['decoder_attention_pairs'][name] = sum(
                len(batch) * length ** 2 for batch, length in zip(schedule, maxima, strict=True))
            loss = []
            started = perf_counter()
            for batch, rate in zip(schedule, rates, strict=True):
                optimizer.param_groups[0]['lr'] = rate
                inputs = torch.stack([features[i] for i in batch]).to(args.device) if features is not None else None
                loss.append(update(model, optimizer, [encoded[i] for i in batch], args.device, codec.size, inputs))
            audit_training[mode]['training_seconds'][name] = perf_counter() - started
            state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
            torch.save(dict(model=state, vocabulary=codec.vocab, config=dict(
                paradigm=mode, backbone=args.backbone, positions=args.positions, width=args.width,
                layers=args.layers, model_vocab=max(c.size for c in codecs.values()),
                formula_sha256=data_audit['formula_sha256'], split_sha256=data_audit['split_sha256'])),
                folder / 'checkpoint.pt')
            del optimizer
            results = []
            for index, (row, i) in enumerate(ids[args.evaluation_split]):
                obs = observation(row, i)
                model.load_state_dict(state)
                model.eval()
                with torch.inference_mode():
                    memory = model.encode(torch.from_numpy(obs.features())[None].to(args.device)) if mode == 1 else None
                rounds = 1 if mode == 1 else args.rounds
                target_optimizer = torch.optim.AdamW(model.parameters(), lr=args.feedback_lr) if mode == 3 else None
                candidates, traces = [], []
                top_model_gre = None
                for round_id in range(rounds):
                    proposals = generate(model, codec, args.device, args.candidates, args.positions,
                                         args.seed + 1009 * index + round_id, memory)
                    if round_id == 0:
                        try:
                            top_model_gre = tuple(codec.decode(max(proposals, key=lambda pair: pair[1])[0]))
                        except (ValueError, KeyError, RecursionError):
                            pass
                    scored, totals = evaluate_candidates(proposals, codec, obs)
                    candidates.extend(scored)
                    totals['feedback_updates'] = 0
                    totals['feedback_examples'] = 0
                    if mode == 3 and not args.no_feedback and round_id < rounds - 1:
                        elite = feedback_sequences(scored, codec, args.positions, args.elite)
                        if elite:
                            update(model, target_optimizer, elite, args.device, codec.size)
                            totals['feedback_updates'] = 1
                            totals['feedback_examples'] = len(elite)
                    traces.append(dict(totals))
                metrics = outcomes(candidates, tuple(row['gre_ids']), row['coefficients'][i], top_model_gre)
                selected = metrics['selected']
                metrics['trajectory_relative_l2'] = (obs.rollout_error(selected['gre'], selected['coefficients'])
                                                     if selected else None)
                results.append(dict(system=row['id'], simulation=row['simulation_ids'][i], rounds=traces, **metrics))
            save(folder / 'results.json', dict(evaluation_split=args.evaluation_split, training_loss=loss, predictions=results))
            audit_evaluation[mode][name] = {
                'evaluation_split': args.evaluation_split,
                'observation_order_sha256': digest([[r['system'], r['simulation']] for r in results]),
                'rounds': rounds, 'proposals_per_round': args.candidates,
                'actual_proposals': sum(t['proposed'] for r in results for t in r['rounds']),
                'parsed': sum(t.get('parsed', 0) for r in results for t in r['rounds']),
                'fitted': sum(t.get('fitted', 0) for r in results for t in r['rounds']),
                'feedback_enabled': mode == 3 and not args.no_feedback,
                'feedback_examples': sum(t['feedback_examples'] for r in results for t in r['rounds']),
                'feedback_updates': sum(t['feedback_updates'] for r in results for t in r['rounds']),
                'successful_rollouts': sum(r['trajectory_relative_l2'] is not None for r in results),
                'structure_recovery_rate': sum(r['structure_recovered'] for r in results) / len(results),
            }
            print(f'paradigm={mode} codec={name} loss={loss[-1]:.4f} {audit_evaluation[mode][name]}', flush=True)

    for mode, group in audit_training.items():
        for field in ('shared_shapes_sha256', 'initialization_sha256', 'parameter_counts'):
            if len(set(group[field].values())) != 1:
                raise RuntimeError(f'Training mismatch in paradigm {mode}: {field}')
    save(args.out / 'audit-training.json', audit_training)
    for mode, group in audit_evaluation.items():
        for key in ('observation_order_sha256', 'rounds', 'proposals_per_round', 'actual_proposals', 'feedback_enabled'):
            if len({v[key] for v in group.values()}) != 1:
                raise RuntimeError(f'Evaluation mismatch in paradigm {mode}: {key}')
    save(args.out / 'audit-evaluation.json', audit_evaluation)



def audit_observations(args, ids):
    report = {}
    for partition, examples in ids.items():
        fitted, scored, files = 0, 0, []
        for row, index in examples:
            sim = row['simulation_ids'][index]
            obs = read_observation(args.cache, row, sim)
            if not np.isfinite(obs.features()).all():
                raise ValueError(f'Nonfinite model input: {row["id"]}, {sim}')
            files.append([row['id'], sim])
            if index == 0:
                try:
                    obs.fit(tuple(row['gre_ids']))
                    fitted += 1
                except (ValueError, FloatingPointError, np.linalg.LinAlgError):
                    pass
                scored += 1
        report[partition] = dict(observations=len(files), order_sha256=digest(files),
                                 true_skeleton_fit_attempts=scored, true_skeleton_fits=fitted)
    save(args.out / 'audit-observations.json', report)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--split', type=Path, required=True)
    parser.add_argument('--cache', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--formulas', type=Path)
    parser.add_argument('--paradigms', type=int, choices=(1, 3), nargs='+', default=(1, 3))
    parser.add_argument('--backbone', choices=('unet', 'fno'), default='unet')
    parser.add_argument('--device', default='cpu')
    parser.add_argument('--smoke', action='store_true')
    parser.add_argument('--audit-only', action='store_true')
    parser.add_argument('--seed', type=int, default=525)
    parser.add_argument('--capacity', type=int, default=128)
    parser.add_argument('--positions', type=int, default=256)
    parser.add_argument('--width', type=int, default=64)
    parser.add_argument('--layers', type=int, default=2)
    budget = parser.add_mutually_exclusive_group()
    budget.add_argument('--steps', type=int, default=200)
    budget.add_argument('--epochs', type=int)
    parser.add_argument('--evaluation-split', choices=('validation', 'test'), default='validation')
    parser.add_argument('--batch', type=int, default=16)
    parser.add_argument('--candidates', type=int, default=32)
    parser.add_argument('--rounds', type=int, default=3)
    parser.add_argument('--no-feedback', action='store_true', help='Keep paradigm 3 rounds and proposal budget without model updates')
    parser.add_argument('--elite', type=int, default=4)
    parser.add_argument('--lr', type=float, default=0.001)
    parser.add_argument('--feedback-lr', type=float, default=0.0001)
    parser.add_argument('--cpu-threads', type=int, default=2)
    args = parser.parse_args()
    if len(set(args.paradigms)) != len(args.paradigms) or min(
            args.width, args.layers, args.steps, args.batch, args.candidates,
            args.rounds, args.elite, args.cpu_threads) < 1 or args.width % 8 or args.positions < 3 or (args.epochs is not None and args.epochs < 1):
        parser.error('Use a positive budget, distinct paradigms and a width divisible by eight')
    benchmark(args)


if __name__ == '__main__':
    main()
