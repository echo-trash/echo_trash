import argparse
from pathlib import Path

from rfdetr import RFDETRSegLarge

here = Path(__file__).resolve().parent
parser = argparse.ArgumentParser()
parser.add_argument('--data', type=Path, default=here/'dataset')
parser.add_argument('--epochs', type=int, default=10)
parser.add_argument('--resume', type=Path)
parser.add_argument('--output', type=Path, default=here/'runs')
args = parser.parse_args()
data = args.data.resolve()/'coco'
for split in ('train', 'valid'):
    if not (data/split/'_annotations.coco.json').is_file():
        parser.error(f'데이터셋 ZIP을 먼저 풀어주세요: {data/split}')

model = RFDETRSegLarge(pretrain_weights=str(here/'rf-detr-seg-large.pt'), gradient_checkpointing=True)
model.train(dataset_dir=str(data), output_dir=str(args.output.resolve()), epochs=args.epochs,
            batch_size=1, grad_accum_steps=8, num_workers=2, early_stopping=True,
            early_stopping_patience=3, eval_backend='faster_coco_eval', tensorboard=False,
            run_test=False, seed=260391, resume=str(args.resume.resolve()) if args.resume else None)
