"""Compare exported CPU predictor with dynamic-model outputs on real inputs."""
import json
import os
from pathlib import Path
os.environ.setdefault('OMP_NUM_THREADS', '1')
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
import cv2
import numpy as np
import paddle.inference as pi
from infer import ROOT, load, predict, RecResizeImg


if __name__ == '__main__':
    directory = ROOT / 'exports/frozen-bn'
    config = pi.Config(str(directory / 'inference.json'), str(directory / 'inference.pdiparams'))
    config.disable_gpu()
    config.disable_glog_info()
    config.set_cpu_math_library_num_threads(1)
    predictor = pi.create_predictor(config)
    model, decoder = load(ROOT / 'runs/frozen-bn-warmup/best_accuracy.pdparams')
    rows = json.loads((ROOT / 'data/real-v1/manifest.json').read_text())[:8]
    paths = [ROOT / 'data/real-v1' / r['image'] for r in rows]
    dynamic = predict(model, decoder, paths)
    resize = RecResizeImg(image_shape=[3, 48, 320])
    static = []
    for path in paths:
        im = resize({'image': cv2.imread(str(path))})['image'][None]
        handle = predictor.get_input_handle(predictor.get_input_names()[0])
        handle.reshape(im.shape)
        handle.copy_from_cpu(im)
        predictor.run()
        output = predictor.get_output_handle(predictor.get_output_names()[0]).copy_to_cpu()
        text, confidence = decoder(output)[0]
        static.append(dict(text=text, confidence=float(confidence)))
    report = dict(samples=len(paths), same_text=all(d['text'] == s['text'] for d, s in zip(dynamic, static)),
                  dynamic=dynamic, static=static, device='CPU', ground_truth_available=False)
    (ROOT / 'reports/export-consistency.json').write_text(json.dumps(report, ensure_ascii=False, indent=2))
    if not report['same_text']:
        raise ValueError('exported model text differs from dynamic model')
    print(json.dumps(report, ensure_ascii=False, indent=2))
