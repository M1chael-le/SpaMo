"""Resize PHOENIX-2014-T frames (210x260) to 256x256 (Lanczos).

Lanczos gave the closest match to the authors' released CLIP features
(cosine 0.9994 on a dev video; bicubic 0.998, bilinear 0.995, no resize 0.947).

The feature extraction scripts read Phoenix frames from
<video_root>/features/fullFrame-256x256px/<split>/<video>/*.png
(utils/helpers.py:get_img_list), but the official release only ships
fullFrame-210x260px. This writes the resized copy with the same layout.
"""
import argparse
import glob
import os
import os.path as osp
from multiprocessing import Pool

from PIL import Image


def get_parser():
    parser = argparse.ArgumentParser()
    parser.add_argument('--src_root', required=True,
                        help='PHOENIX-2014-T dir containing features/fullFrame-210x260px')
    parser.add_argument('--dst_root', required=True,
                        help='output dir; frames go to <dst_root>/features/fullFrame-256x256px')
    parser.add_argument('--size', type=int, default=256)
    parser.add_argument('--workers', type=int, default=16)
    return parser


def resize_video(job):
    src_dir, dst_dir, size = job
    os.makedirs(dst_dir, exist_ok=True)
    n = 0
    for src in sorted(glob.glob(osp.join(src_dir, '*.png'))):
        dst = osp.join(dst_dir, osp.basename(src))
        if osp.exists(dst):
            continue
        Image.open(src).convert('RGB').resize((size, size), Image.LANCZOS).save(dst)
        n += 1
    return n


def main():
    args = get_parser().parse_args()
    src_base = osp.join(args.src_root, 'features', 'fullFrame-210x260px')
    dst_base = osp.join(args.dst_root, 'features', f'fullFrame-{args.size}x{args.size}px')

    jobs = []
    for split in ['train', 'dev', 'test']:
        for video in sorted(os.listdir(osp.join(src_base, split))):
            jobs.append((osp.join(src_base, split, video), osp.join(dst_base, split, video), args.size))

    total = 0
    with Pool(args.workers) as pool:
        for i, n in enumerate(pool.imap_unordered(resize_video, jobs, chunksize=8), 1):
            total += n
            if i % 500 == 0 or i == len(jobs):
                print(f'{i}/{len(jobs)} videos, {total} frames written', flush=True)


if __name__ == '__main__':
    main()
