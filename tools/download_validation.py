"""Download the pinned validation splits used by the shared-neighbor notebook."""
import argparse
from pathlib import Path, PurePosixPath
from shutil import copyfileobj
from zipfile import ZipFile

DATASET_SOURCES = {
    'pc59': ('Chowkey/PC59_OVSS', '44124e7d70b807783764a4f21bb9372e43ad8785'),
    'ade20k': ('Chowkey/ADE20k_OVSS', 'a21dd26cc2f6f46d67b9f6a9b92ad09cb3ffec21'),
}
EXPECTED_IMAGES = {'pc59': 5105, 'ade20k': 2000}


def validate_files(root, images, masks, image_ids):
    image_ids = set(image_ids)
    found_images = {p.stem for p in (root / images).glob('*.jpg')}
    found_masks = {p.stem for p in (root / masks).glob('*.png')}
    missing = image_ids - (found_images & found_masks)
    if missing:
        raise RuntimeError(f'{root}: {len(missing)} images or masks are missing.')

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset', choices=DATASET_SOURCES, required=True)
    parser.add_argument('--data-root', type=Path, required=True)
    args = parser.parse_args()
    from huggingface_hub import hf_hub_download, snapshot_download

    dataset = args.dataset
    root = args.data_root.resolve()
    repo_id, revision = DATASET_SOURCES[dataset]
    hub_args = dict(repo_id=repo_id, repo_type='dataset', revision=revision)
    if dataset == 'pc59':
        split = 'ImageSets/SegmentationContext/val.txt'
        cached_ids = (root / split).read_text().split() if (root / split).is_file() else []
        cached_images = {p.stem for p in (root / 'JPEGImages').glob('*.jpg')}
        cached_masks = {p.stem for p in (root / 'SegmentationClassContext').glob('*.png')}
        already_prepared = (len(set(cached_ids)) == EXPECTED_IMAGES[dataset]
                            and set(cached_ids) <= cached_images & cached_masks)
        if not already_prepared:
            snapshot_download(
                **hub_args, local_dir=root,
                allow_patterns=[split, 'JPEGImages/*.jpg', 'SegmentationClassContext/*.png'],
            )
        ids = (root / split).read_text().split()
        images, masks = 'JPEGImages', 'SegmentationClassContext'
    else:
        images, masks = 'images/validation', 'annotations/validation'
        ids = sorted(p.stem for p in (root / images).glob('*.jpg'))
        existing_masks = {p.stem for p in (root / masks).glob('*.png')}
        if len(ids) != EXPECTED_IMAGES[dataset] or set(ids) != existing_masks:
            archive = hf_hub_download(**hub_args, filename='ADEChallengeData2016.zip')
            with ZipFile(archive) as z:
                for name in z.namelist():
                    member = PurePosixPath(name)
                    suffix = member.parts[-3:-1]
                    if suffix == ('images', 'validation') and member.suffix == '.jpg':
                        target = root / images / member.name
                    elif suffix == ('annotations', 'validation') and member.suffix == '.png':
                        target = root / masks / member.name
                    else:
                        continue
                    target.parent.mkdir(parents=True, exist_ok=True)
                    with z.open(name) as source, target.open('wb') as output:
                        copyfileobj(source, output)
            ids = sorted(p.stem for p in (root / images).glob('*.jpg'))
    if len(ids) != EXPECTED_IMAGES[dataset] or len(set(ids)) != len(ids):
        raise RuntimeError(f'{dataset}: expected {EXPECTED_IMAGES[dataset]} distinct validation IDs, found {len(set(ids))}.')
    validate_files(root, images, masks, ids)
    print(f'{dataset}: validated {len(ids):,} image and mask pairs at {root}')


if __name__ == '__main__':
    main()
