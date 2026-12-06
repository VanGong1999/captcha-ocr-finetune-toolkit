"""CPU model drafts for an isolated model-assisted TEST queue; never write labels.

One shot snapshots the available manifest. --watch accepts atomic manifest appends
until the raw collector has exit-code.txt + summary.json, or --max-rows is reached.
The review service must always give human annotation history priority over drafts.
"""
import argparse
import datetime
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import tempfile
import time

from generate_mps_proposals import annotation_proposal, encode_records, validate_proposal
from tax_captcha import parse_prompt

ROOT = Path(__file__).resolve().parents[1]


def digest(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def now():
    return datetime.datetime.now(datetime.timezone.utc).isoformat()


def read_optional(path):
    return path.read_bytes() if path.is_file() else b''


def sync_directory(path):
    fd = os.open(path, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def write_exclusive(path, payload):
    with path.open('xb') as stream:
        stream.write(payload); stream.flush(); os.fsync(stream.fileno())


def json_bytes(value):
    return (json.dumps(value, ensure_ascii=False, indent=2) + '\n').encode()


def human_ids(raw, anchor=b''):
    """Read human history only to exclude IDs, never extract truth for inference."""
    if not raw.startswith(anchor):
        raise ValueError('human history was rewritten or removed')
    ids = set()
    for line in raw.decode('utf-8').splitlines():
        if line.strip():
            record = json.loads(line)
            if not isinstance(record.get('id'), str):
                raise ValueError('invalid human history id')
            ids.add(record['id'])
    return ids


def image_path(data, row):
    relative = row.get('image')
    if not isinstance(relative, str) or not relative or Path(relative).is_absolute():
        raise ValueError('relative contained image path required')
    target = (data / relative).resolve()
    if not target.is_relative_to(data.resolve()) or target == data.resolve():
        raise ValueError('image path escapes model-assisted dataset')
    return target


def validate_snapshot(data, previous=None):
    """Enforce isolation, file identity, fixed prompt mode and append-only rows."""
    data = Path(data)
    policy = json.loads((data / 'policy.json').read_text())
    if policy.get('role') != 'real_model_assisted_test' or policy.get('training_allowed') is not False:
        raise ValueError('model-assisted TEST policy required; training must be forbidden')
    rows = json.loads((data / 'manifest.json').read_text())
    if not isinstance(rows, list):
        raise ValueError('manifest must be a list')
    if previous is not None and (len(rows) < len(previous) or rows[:len(previous)] != previous):
        raise ValueError('manifest mutation/removal/reorder: append-only rows required')
    seen = set()
    for row in rows:
        if not isinstance(row, dict) or row.get('split') != 'test':
            raise ValueError('every row must have fixed TEST split')
        ident = row.get('id')
        if not isinstance(ident, str) or not re.fullmatch('[0-9a-f]{64}', ident) or ident in seen:
            raise ValueError('unique SHA256 image identifiers required')
        seen.add(ident)
        mode = parse_prompt(row.get('source_prompt'))
        if row.get('requested_modes') != [mode]:
            raise ValueError('source_prompt/requested_modes disagree')
        if digest(image_path(data, row)) != ident:
            raise ValueError('input image identity mismatch')
    return rows


def collector_terminal(data):
    code, summary = data / 'exit-code.txt', data / 'summary.json'
    if not code.is_file() or not summary.is_file():
        return False
    # A complete pair is terminal even after collector failure; never wait forever.
    int(code.read_text().strip())
    if not isinstance(json.loads(summary.read_text()), dict):
        raise ValueError('invalid raw collector terminal summary')
    return True


def publish(data, run, rows, results, history_anchor, expected_active):
    """CAS-check external drafts, recheck human appends, retain every version.

    Atomic replacement never touches annotations. A human save after the final
    check still wins in the review service; every output here stays suggested.
    """
    data, run = Path(data), Path(run)
    active = data / 'proposals.jsonl'
    if read_optional(active) != expected_active:
        raise ValueError('external writer changed active proposals; refusing overwrite')
    allowed = {r['id']: r for r in rows}; by_id = {}
    for record in results:
        validate_proposal(record)
        if record['id'] not in allowed or record['id'] in by_id:
            raise ValueError('unknown or duplicate proposal id')
        if record['target_color'] != parse_prompt(allowed[record['id']]['source_prompt']):
            raise ValueError('proposal mode differs from fixed source prompt')
        by_id[record['id']] = record
    activations = run / 'activations'; activations.mkdir(exist_ok=True)
    sequence = len(list(activations.iterdir())) + 1
    version = activations / f'{sequence:06d}'; version.mkdir()
    write_exclusive(version / 'previous-proposals.jsonl', expected_active)
    sync_directory(version); sync_directory(activations)
    observed_history = history_anchor
    for _ in range(8):
        history = read_optional(data / 'annotations.jsonl')
        reviewed = human_ids(history, observed_history)
        observed_history = history
        selected = [by_id[r['id']] for r in rows if r['id'] in by_id and r['id'] not in reviewed]
        payload = encode_records(selected)
        fd, temporary = tempfile.mkstemp(prefix='.proposals-full-data-', suffix='.tmp', dir=data)
        try:
            with os.fdopen(fd, 'wb') as stream:
                stream.write(payload); stream.flush(); os.fsync(stream.fileno())
            # Keep new human saves out of the next activated view even during staging.
            current = read_optional(data / 'annotations.jsonl')
            human_ids(current, history)
            observed_history = current
            if current != history:
                continue
            if read_optional(active) != expected_active:
                raise ValueError('external writer changed active proposals; refusing overwrite')
            write_exclusive(version / 'activated-proposals.jsonl', payload)
            write_exclusive(version / 'activation.json', json_bytes(dict(created_utc=now(),
                previous_sha256=hashlib.sha256(expected_active).hexdigest(),
                active_sha256=hashlib.sha256(payload).hexdigest(), activated=len(selected),
                human_ids_at_activation=len(reviewed), human_annotations_written=False)))
            sync_directory(version)
            # Check again after retention fsyncs; a reviewer may have saved meanwhile.
            final_history = read_optional(data / 'annotations.jsonl')
            human_ids(final_history, observed_history)
            observed_history = final_history
            if final_history != history:
                (version / 'activated-proposals.jsonl').unlink(); (version / 'activation.json').unlink()
                continue
            if read_optional(active) != expected_active:
                raise ValueError('external writer changed active proposals; refusing overwrite')
            os.replace(temporary, active); sync_directory(data)
            return dict(active=payload, activated=len(selected), version=sequence)
        finally:
            if Path(temporary).exists():
                Path(temporary).unlink()
    raise ValueError('human history kept changing during activation; drafts retained in run')


def proposal_runtime_source_hashes():
    from full_data_final import runtime_source_hashes
    hashes = runtime_source_hashes()
    root = Path(__file__).resolve().parent
    for name in ('generate_full_data_proposals.py', 'generate_mps_proposals.py'):
        hashes[name] = digest(root / name)
    return hashes


def assert_runtime_sources(expected):
    if proposal_runtime_source_hashes() != expected:
        raise ValueError('runtime source changed during proposal run')


def validate_checkpoint_binding(config, checkpoint_sha):
    if config.get('checkpoint_sha256') != checkpoint_sha:
        raise ValueError('pipeline/checkpoint SHA256 mismatch: selected checkpoint required')


def model_file_hashes(model):
    return {p.relative_to(model).as_posix(): digest(p) for p in sorted(model.rglob('*'))
        if p.is_file() and (p.name in ('config.json', 'preprocessor_config.json')
                           or p.suffix in ('.safetensors', '.bin') or p.name.endswith('.index.json'))}


def load_runtime(args):
    """The exact standalone CLI checkpoint/vocabulary guard and prediction path."""
    # Set offline before importing transformers or torch. No network fallback.
    os.environ['HF_HUB_OFFLINE'] = '1'; os.environ['TRANSFORMERS_OFFLINE'] = '1'
    runtime_hashes = proposal_runtime_source_hashes()
    import cv2
    import torch
    from full_data_predict import predict_image, validate_pipeline, characters_digest
    from mps_ocr import load_model
    from mps_resume import verified_digest
    torch.set_num_threads(2)
    model_files = model_file_hashes(args.model)
    pipeline_raw = args.pipeline_config.read_bytes()
    pipeline_sha = hashlib.sha256(pipeline_raw).hexdigest()
    pipeline_config = json.loads(pipeline_raw)
    checkpoint_sha = verified_digest(args.checkpoint) if args.checkpoint else None
    validate_checkpoint_binding(pipeline_config, checkpoint_sha)
    model, characters = load_model(args.model, 'cpu')
    config = validate_pipeline(pipeline_config, characters)
    if args.checkpoint:
        state = torch.load(args.checkpoint, map_location='cpu', weights_only=False)
        source_chars = state.get('contract', {}).get('characters') if state.get('schema') == 2 else state.get('characters')
        if source_chars != characters:
            raise ValueError('Checkpoint/model vocabulary mismatch')
        model.load_state_dict(state['model'], strict=True); del state
    model.to('cpu'); model.eval()
    source = dict(model='full-data verified local model', full_model=str(args.model.resolve()),
        model_weight_sha256={p.name: digest(p) for p in args.model.glob('*.safetensors')},
        full_model_files_sha256=model_files,
        checkpoint=str(args.checkpoint.resolve()) if args.checkpoint else None,
        checkpoint_sha256=checkpoint_sha, pipeline_config=str(args.pipeline_config.resolve()),
        pipeline_sha256=pipeline_sha, characters_sha256=characters_digest(characters),
        runtime_source_sha256=runtime_hashes,
        device='cpu', channel_order='bgr', proposal_run=args.output.name)
    assert_runtime_sources(runtime_hashes)
    if model_file_hashes(args.model) != model_files or digest(args.pipeline_config) != pipeline_sha:
        raise ValueError('model/pipeline source changed during loading')
    if args.checkpoint and verified_digest(args.checkpoint) != checkpoint_sha:
        raise ValueError('checkpoint source changed during loading')
    def predict(path, mode, prompt):
        assert_runtime_sources(runtime_hashes)
        image = cv2.imread(str(path))
        if image is None:
            raise ValueError('input image missing or unreadable')
        result = predict_image(model, characters, image, mode, config, device='cpu',
            sources=dict(source, image_sha256=digest(path), source_prompt=prompt))
        assert_runtime_sources(runtime_hashes)
        return result
    return predict, source


def run(args, *, predictor=None, source=None, sleep=time.sleep):
    """Incremental queue processor. Injected predictor is for isolated CPU tests."""
    if args.device != 'cpu':
        raise ValueError('only CPU is allowed while main training is live')
    if args.max_rows < 1 or args.interval <= 0:
        raise ValueError('positive --max-rows and --interval required')
    data, output = Path(args.data).resolve(), Path(args.output).resolve()
    if output == data or output.is_relative_to(data):
        raise ValueError('output run must be separate from dataset')
    rows = validate_snapshot(data)
    history = read_optional(data / 'annotations.jsonl'); human_ids(history)
    active = read_optional(data / 'proposals.jsonl')
    output.mkdir(parents=True, exist_ok=False)
    started = time.perf_counter(); results = []; processed = set(); previous = rows
    # Only the manifest and IDs are retained here; no human truth is copied.
    write_exclusive(output / 'manifest-at-start.json', json_bytes(rows))
    write_exclusive(output / 'run-config.json', json_bytes(dict(data=str(data), device='cpu',
        watch=args.watch, interval=args.interval, max_rows=args.max_rows, created_utc=now(),
        model=str(args.model), checkpoint=str(args.checkpoint) if args.checkpoint else None,
        pipeline_config=str(args.pipeline_config), human_annotations_written=False)))
    last_human = history; last_published_human = None; last_published_count = -1
    # Advisory ownership prevents another instance of this worker racing activation.
    # Other writers are detected by active-byte comparison before every replace.
    with (data / '.full-data-proposals.lock').open('a+b') as ownership:
        try:
            fcntl.flock(ownership, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise ValueError('another full-data proposal worker owns dataset') from error
        with (output / 'predictions.jsonl').open('xb') as retained:
            while True:
                if source and 'runtime_source_sha256' in source:
                    assert_runtime_sources(source['runtime_source_sha256'])
                current_human = read_optional(data / 'annotations.jsonl')
                reviewed = human_ids(current_human, last_human); last_human = current_human
                for row in rows:
                    if row['id'] in processed or row['id'] in reviewed or len(processed) >= args.max_rows:
                        continue
                    # Reread only IDs immediately before inference, never human text.
                    current_human = read_optional(data / 'annotations.jsonl')
                    reviewed = human_ids(current_human, last_human); last_human = current_human
                    if row['id'] in reviewed:
                        continue
                    if predictor is None:
                        predictor, source = load_runtime(args)
                        write_exclusive(output / 'provenance.json', json_bytes(source))
                    path = image_path(data, row)
                    if digest(path) != row['id']:
                        raise ValueError('input image identity mismatch before inference')
                    prediction = predictor(path, row['requested_modes'][0], row['source_prompt'])
                    if digest(path) != row['id']:
                        raise ValueError('input image identity changed during inference')
                    record = annotation_proposal(row, prediction, dict(source or {},
                        generated_utc=now(), source_prompt=row['source_prompt'],
                        proposal_role='unreviewed_model_assistance', training_allowed=False))
                    validate_proposal(record)
                    retained.write(encode_records([record])); retained.flush(); os.fsync(retained.fileno())
                    results.append(record); processed.add(row['id'])
                    # Publish each result promptly so the reviewer can start immediately.
                    activation = publish(data, output, rows, results, history, active)
                    active = activation['active']; last_published_count = len(results)
                    last_published_human = read_optional(data / 'annotations.jsonl')
                    print(json.dumps(dict(event='suggested', id=row['id'], predicted=len(processed)), ensure_ascii=False), flush=True)
                current_human = read_optional(data / 'annotations.jsonl')
                human_ids(current_human, last_human); last_human = current_human
                # Also remove newly reviewed drafts during idle watch iterations.
                if len(results) != last_published_count or current_human != last_published_human:
                    activation = publish(data, output, rows, results, history, active)
                    active = activation['active']; last_published_count = len(results); last_published_human = current_human
                if len(processed) >= args.max_rows:
                    reason = 'max_rows'; break
                if not args.watch:
                    reason = 'snapshot_complete'; break
                next_rows = validate_snapshot(data, previous)
                previous = next_rows
                if next_rows != rows:
                    rows = next_rows; continue
                if collector_terminal(data):
                    # Terminal marker follows the final atomic manifest write.
                    # Read again after observing it to close the append/stop race.
                    final_rows = validate_snapshot(data, previous)
                    if final_rows != rows:
                        rows = final_rows; previous = rows; continue
                    reason = 'collector_terminal'; break
                sleep(args.interval)
                rows = validate_snapshot(data, previous); previous = rows
    if source and 'runtime_source_sha256' in source:
        assert_runtime_sources(source['runtime_source_sha256'])
    report = dict(predicted=len(processed), activated=len(active.splitlines()), stop_reason=reason,
        manifest_rows=len(rows), elapsed_seconds=time.perf_counter()-started,
        human_annotations_written=False, status='suggested', completed_utc=now())
    write_exclusive(output / 'report.json', json_bytes(report))
    write_exclusive(output / 'exit-code.txt', b'0\n'); sync_directory(output)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, required=True)
    parser.add_argument('--model', type=Path, required=True)
    parser.add_argument('--checkpoint', type=Path)
    parser.add_argument('--pipeline-config', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True, help='new, nonexisting run directory')
    parser.add_argument('--device', choices=['cpu'], default='cpu')
    parser.add_argument('--watch', action='store_true')
    parser.add_argument('--interval', type=float, default=5)
    parser.add_argument('--max-rows', type=int, default=500)
    args = parser.parse_args()
    existed_at_start = args.output.exists()
    try:
        report = run(args)
    except Exception as error:
        # Error evidence belongs only to a run this invocation created.
        if not existed_at_start and args.output.is_dir() and not (args.output / 'exit-code.txt').exists():
            try:
                write_exclusive(args.output / 'error.json', json_bytes(dict(error=type(error).__name__, message=str(error), failed_utc=now())))
                write_exclusive(args.output / 'exit-code.txt', b'1\n')
            except FileExistsError:
                pass
        raise
    print(json.dumps(report, ensure_ascii=False, indent=2), flush=True)


if __name__ == '__main__':
    main()
