"""Augment structured labels with real CTU patches extracted from RAISE YUV files."""

import argparse
import collections
import os
import re
import time
from typing import Any, Dict, Iterator, List, Optional, Sequence, Tuple

import torch

try:  # Progress feedback if tqdm is available
    from tqdm import tqdm
except ImportError:  # pragma: no cover - optional dependency
    tqdm = None

from dataset_utils import (
    VideoCaptureYUV,
    file2lst,
    get_file_metadata_info_mod,
    lst2file,
)

DEFAULT_LABELS_ROOT = r"C:\Users\adibr\Desktop\Anant\MTECH\sem3\MSE-CNN-Implementations-main\structured_labels"
DEFAULT_YUV_ROOT = r"C:\Users\adibr\Desktop\Anant\MTECH\sem3\MSE-CNN-Implementations-main\acutal_image_Data_RAISE"
DEFAULT_OUTPUT_ROOT = os.path.join(DEFAULT_LABELS_ROOT, "with_real_ctu")
DEFAULT_SPLITS: Tuple[str, ...] = ("train", "val", "test")
DEFAULT_VIDEO_EXTENSIONS: Tuple[str, ...] = (".yuv", ".YUV", ".y4m")
DEFAULT_TARGET_RESOLUTION = "768x512"

PIC_NAME_OVERRIDES: Dict[str, str] = {
    "raise_train_768x512_enc": "RAISE_Train_768x512",
    "raise_valid_768x512_enc": "RAISE_Valid_768x512",
    "raise_test_768x512_enc": "RAISE_Test_768x512",
    "raise_train_1536x1024_enc": "RAISE_Train_1536x1024",
    "raise_valid_1536x1024_enc": "RAISE_Valid_1536x1024",
    "raise_test_1536x1024_enc": "RAISE_Test_1536x1024",
    "raise_train_2304x1536_enc": "RAISE_Train_2304x1536",
    "raise_valid_2304x1536_enc": "RAISE_Valid_2304x1536",
    "raise_test_2304x1536_enc": "RAISE_Test_2304x1536",
    "raise_train_2880x1920_enc": "RAISE_Train_2880x1920",
    "raise_valid_2880x1920_enc": "RAISE_Valid_2880x1920",
    "raise_test_2880x1920_enc": "RAISE_Test_2880x1920",
}


def _normalise_name(name: str) -> str:
    base = os.path.basename(name)
    if base.lower().endswith(".txt"):
        base = base[:-4]
    return os.path.splitext(base)[0]


def _candidate_bases(name: str) -> Iterator[str]:
    base = _normalise_name(name)
    lower = base.lower()
    ordered = collections.OrderedDict.fromkeys([base])
    override = PIC_NAME_OVERRIDES.get(lower)
    if override:
        ordered.setdefault(override, None)
    if "_enc" in lower:
        ordered.setdefault(re.sub("_enc", "", base, flags=re.IGNORECASE), None)
        if lower.endswith("_enc"):
            ordered.setdefault(base[:-4], None)
    if "_processed" in lower:
        ordered.setdefault(re.split("_processed", base, maxsplit=1)[0], None)
    ordered.setdefault(base.replace("Enc", ""), None)
    for candidate in ordered:
        if candidate:
            yield candidate


def _to_int(value: Any, default: int = 0) -> int:
    try:
        return int(value)
    except Exception:
        return default


class CUFrameExtractor:
    def __init__(self, yuv_root: str, extensions: Sequence[str] = DEFAULT_VIDEO_EXTENSIONS) -> None:
        self.yuv_root = yuv_root
        self.extensions = tuple(ext.strip() for ext in extensions if ext)
        self._extensions_lower = tuple(ext.lower() for ext in self.extensions)
        self._path_cache: Dict[str, str] = {}
        self._resolution_cache: Dict[str, Tuple[int, int]] = {}
        self._captures: Dict[str, VideoCaptureYUV] = {}
        self._frame_cache: Dict[Tuple[str, int], Any] = {}
        self._file_index: Optional[Dict[str, List[str]]] = None

    def close(self) -> None:
        for capture in self._captures.values():
            try:
                capture.f.close()
            except Exception:
                pass
        self._captures.clear()
        self._frame_cache.clear()

    def extract(self, pic_name: str, poc: int, cu_pos: Dict[str, Any], cu_size: Dict[str, Any]) -> torch.Tensor:
        yuv_path = self._resolve_path(pic_name)
        base_name = _normalise_name(yuv_path)
        height, width = self._resolve_resolution(pic_name, base_name)
        return self._slice_ctu(yuv_path, (height, width), _to_int(poc), cu_pos, cu_size)

    def _resolve_path(self, pic_name: str) -> str:
        if not self.yuv_root:
            raise FileNotFoundError("YUV root directory is not configured")
        if not os.path.isdir(self.yuv_root):
            raise FileNotFoundError(f"YUV root directory not found: {self.yuv_root}")
        for candidate in _candidate_bases(pic_name):
            lower = candidate.lower()
            cached = self._path_cache.get(lower)
            if cached and os.path.isfile(cached):
                return cached
            path = self._find_path(candidate)
            if path:
                self._path_cache[lower] = path
                return path
        raise FileNotFoundError(f"Could not locate YUV file for '{pic_name}' in '{self.yuv_root}'")

    def _find_path(self, candidate: str) -> Optional[str]:
        if self._file_index is None:
            index: Dict[str, List[str]] = collections.defaultdict(list)
            for root, _dirs, files in os.walk(self.yuv_root):
                for file_name in files:
                    if os.path.splitext(file_name)[1].lower() in self._extensions_lower:
                        key = os.path.splitext(file_name)[0].lower()
                        index[key].append(os.path.join(root, file_name))
            self._file_index = index
        lower = candidate.lower()
        paths = self._file_index.get(lower)
        if not paths:
            return None
        return sorted(paths)[0]

    def _resolve_resolution(self, original_name: str, resolved_base: str) -> Tuple[int, int]:
        cached = self._resolution_cache.get(resolved_base.lower())
        if cached:
            return cached
        info = get_file_metadata_info_mod(original_name)
        if not info:
            info = get_file_metadata_info_mod(resolved_base)
        if not info:
            info = get_file_metadata_info_mod(os.path.basename(resolved_base))
        if not info:
            raise ValueError(f"Could not infer resolution for '{original_name}'")
        dims = (int(info["height"]), int(info["width"]))
        self._resolution_cache[resolved_base.lower()] = dims
        return dims

    def _slice_ctu(
        self,
        yuv_path: str,
        resolution: Tuple[int, int],
        poc: int,
        cu_pos: Dict[str, Any],
        cu_size: Dict[str, Any],
    ) -> torch.Tensor:
        capture = self._captures.get(yuv_path)
        if capture is None:
            capture = VideoCaptureYUV(yuv_path, resolution)
            self._captures[yuv_path] = capture
        frame_key = (yuv_path, poc)
        y_plane = self._frame_cache.get(frame_key)
        if y_plane is None:
            ret, _yuv, y_plane, _u, _v = capture.read_raw(poc)
            if not ret:
                raise ValueError(f"Failed to read frame {poc} from '{yuv_path}'")
            self._frame_cache[frame_key] = y_plane
        top = _to_int(cu_pos.get("CU_loc_top"))
        left = _to_int(cu_pos.get("CU_loc_left"))
        height = _to_int(cu_size.get("height"))
        width = _to_int(cu_size.get("width"))
        bottom = top + height
        right = left + width
        if bottom > y_plane.shape[0] or right > y_plane.shape[1]:
            raise ValueError(
                f"CU window {(top, left, height, width)} exceeds frame bounds {y_plane.shape}"
            )
        patch = y_plane[top:bottom, left:right]
        return torch.from_numpy(patch.copy())


def add_real_ctu(entry: Dict[str, Any], extractor: CUFrameExtractor, force: bool = False) -> collections.Counter:
    updates: collections.Counter = collections.Counter()
    base_pic_name = entry.get("pic_name")
    for stage_idx in range(1, 7):
        stage_key = f"stg_{stage_idx}"
        stage_info = entry.get(stage_key)
        if not isinstance(stage_info, dict):
            updates["missing_stage_dict"] += 1
            continue
        if not force and stage_info.get("real_CTU") is not None:
            updates["already_exists"] += 1
            continue
        cu_pos = stage_info.get("cu_pos")
        cu_size = stage_info.get("cu_size")
        if not cu_pos or not cu_size:
            updates["missing_cu_info"] += 1
            continue
        poc = _to_int(stage_info.get("POC", entry.get("POC", 0)))
        pic_name = stage_info.get("pic_name") or base_pic_name or stage_info.get("f_name_label", "")
        if not pic_name:
            updates["missing_pic_name"] += 1
            continue
        try:
            stage_info["real_CTU"] = extractor.extract(pic_name, poc, cu_pos, cu_size)
            updates[stage_key] += 1
        except FileNotFoundError as exc:
            updates["file_not_found"] += 1
            if updates["file_not_found"] <= 5:  # Print first 5 errors
                print(f"[ERROR] File not found - Stage {stage_idx}: {exc}")
        except ValueError as exc:
            updates["value_error"] += 1
            if updates["value_error"] <= 5:  # Print first 5 errors
                print(f"[ERROR] Value error - Stage {stage_idx}: pic={pic_name}, poc={poc}, pos={cu_pos}, size={cu_size}")
                print(f"         Error: {exc}")
        except Exception as exc:
            updates["other_errors"] += 1
            if updates["other_errors"] <= 5:
                print(f"[ERROR] Unexpected error - Stage {stage_idx}: {type(exc).__name__}: {exc}")
    return updates


def _pick_structured_file(
    labels_root: str,
    split_name: str,
    target_resolution: str,
) -> Tuple[str, str]:
    split_dir = os.path.join(labels_root, split_name)
    if not os.path.isdir(split_dir):
        raise FileNotFoundError(f"Structured label split directory not found: '{split_dir}'")
    normalized_target = target_resolution.lower()
    candidates = [
        file_name
        for file_name in os.listdir(split_dir)
        if file_name.lower().endswith(".txt")
        and normalized_target in file_name.lower()
        and "with_real_ctu" not in file_name.lower()
    ]
    if not candidates:
        raise FileNotFoundError(
            f"No structured label file containing '{target_resolution}' found in '{split_dir}'"
        )
    chosen = sorted(candidates)[0]
    return split_dir, chosen


def process_split(
    split_name: str,
    labels_root: str,
    extractor: CUFrameExtractor,
    output_root: str,
    force: bool = False,
    target_resolution: str = DEFAULT_TARGET_RESOLUTION,
) -> collections.Counter:
    split_dir, structured_file = _pick_structured_file(labels_root, split_name, target_resolution)
    input_stub = os.path.join(split_dir, os.path.splitext(structured_file)[0])

    try:
        data = file2lst(input_stub)
    except FileNotFoundError:
        raise FileNotFoundError(
            f"Structured label file not found for split '{split_name}' at '{input_stub}.txt'"
        )
    except Exception as exc:
        raise RuntimeError(f"Failed to load structured labels for '{split_name}': {exc}") from exc

    split_counter: collections.Counter = collections.Counter()
    total_entries = len(data)
    progress_bar = None
    if tqdm is not None:
        progress_bar = tqdm(
            total=total_entries,
            desc=f"{split_name} {target_resolution}",
            unit="entry",
            leave=False,
        )
    split_start = time.perf_counter()

    for entry in data:
        split_counter += add_real_ctu(entry, extractor, force=force)
        if progress_bar is not None:
            progress_bar.update(1)

    if progress_bar is not None:
        progress_bar.close()
    elapsed = time.perf_counter() - split_start

    split_output_dir = os.path.join(output_root, split_name)
    os.makedirs(split_output_dir, exist_ok=True)
    output_stub = os.path.join(
        split_output_dir, f"{os.path.splitext(structured_file)[0]}_with_real_CTU"
    )
    lst2file(data, output_stub)
    
    # Print detailed error breakdown
    print(f"\n[DEBUG] Split '{split_name}' Error Breakdown:")
    print(f"  Total entries processed: {total_entries}")
    print(f"  Successful stage updates: {sum(count for key, count in split_counter.items() if key.startswith('stg_'))}")
    print(f"  Missing stage dict: {split_counter.get('missing_stage_dict', 0)}")
    print(f"  Already exists: {split_counter.get('already_exists', 0)}")
    print(f"  Missing CU info (pos/size): {split_counter.get('missing_cu_info', 0)}")
    print(f"  Missing pic_name: {split_counter.get('missing_pic_name', 0)}")
    print(f"  File not found errors: {split_counter.get('file_not_found', 0)}")
    print(f"  Value errors (bounds/frame): {split_counter.get('value_error', 0)}")
    print(f"  Other errors: {split_counter.get('other_errors', 0)}")
    
    split_counter["elapsed_seconds"] = elapsed
    split_counter["entries"] = total_entries
    return split_counter


def process_structured_data(
    labels_root: str,
    yuv_root: str,
    output_root: Optional[str] = None,
    splits: Sequence[str] = DEFAULT_SPLITS,
    extensions: Sequence[str] = DEFAULT_VIDEO_EXTENSIONS,
    force: bool = False,
    target_resolution: str = DEFAULT_TARGET_RESOLUTION,
) -> None:
    labels_root = labels_root or DEFAULT_LABELS_ROOT
    yuv_root = yuv_root or DEFAULT_YUV_ROOT
    output_root = output_root or DEFAULT_OUTPUT_ROOT

    extractor = CUFrameExtractor(yuv_root, extensions)
    try:
        for split_name in splits:
            print(f"[INFO] Processing split '{split_name}'")
            stats = process_split(
                split_name,
                labels_root,
                extractor,
                output_root,
                force=force,
                target_resolution=target_resolution,
            )
            updated = sum(count for key, count in stats.items() if key.startswith("stg_"))
            elapsed = stats.get("elapsed_seconds", 0.0)
            total_entries = stats.get("entries", 0)
            print(
                "[INFO] Saved split '{split}' | entries={entries} | updated_stages={updated} | "
                "time={elapsed:.2f}s".format(
                    split=split_name,
                    entries=total_entries,
                    updated=updated,
                    elapsed=elapsed,
                )
            )
    finally:
        extractor.close()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Attach real CTU pixel tensors to structured label pickles"
    )
    parser.add_argument(
        "--labels-root",
        default=DEFAULT_LABELS_ROOT,
        help="Directory containing the structured label pickles (train/val/test)",
    )
    parser.add_argument(
        "--yuv-root",
        default=DEFAULT_YUV_ROOT,
        help="Directory containing the RAISE YUV files",
    )
    parser.add_argument(
        "--output-root",
        default=None,
        help="Directory where augmented label pickles will be stored",
    )
    parser.add_argument(
        "--splits",
        default=",".join(DEFAULT_SPLITS),
        help="Comma separated list of label splits to process",
    )
    parser.add_argument(
        "--extensions",
        default=",".join(DEFAULT_VIDEO_EXTENSIONS),
        help="Comma separated list of video file extensions to consider",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Overwrite existing real_CTU tensors if they are already present",
    )
    parser.add_argument(
        "--target-resolution",
        default=DEFAULT_TARGET_RESOLUTION,
        help="Only process structured label files whose name contains this resolution (e.g. 768x512)",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    splits = [split.strip() for split in args.splits.split(",") if split.strip()]
    extensions = tuple(ext.strip() for ext in args.extensions.split(",") if ext.strip())
    process_structured_data(
        labels_root=args.labels_root,
        yuv_root=args.yuv_root,
        output_root=args.output_root,
        splits=splits or DEFAULT_SPLITS,
        extensions=extensions or DEFAULT_VIDEO_EXTENSIONS,
        force=args.force,
        target_resolution=args.target_resolution,
    )


if __name__ == "__main__":
    main()




