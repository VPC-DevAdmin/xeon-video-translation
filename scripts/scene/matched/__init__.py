"""Offline, single-presenter compositing."""

import argparse
import hashlib
import json
from contextlib import ExitStack
from pathlib import Path

import cv2
import torch

from . import daylight, light, media, refine, response
from .composite import Indoor, composite, linear, matte
from .geometry import Geometry, blur, regions


def parse(argv):
    p = argparse.ArgumentParser(
        usage="%(prog)s FG ALPHA BACKGROUND OUT matched [options]", description=__doc__
    )
    for arg in ("fg", "alpha", "background", "out"):
        p.add_argument(arg, type=Path)
    p.add_argument(
        "--tracks",
        type=Path,
        required=True,
        help="Face and hand NPZ, including first source frame",
    )
    p.add_argument(
        "--normals", type=Path, help="Separate DAViD NPZ if absent from --tracks"
    )
    p.add_argument("--skin", choices=["locked", "E", "G10"], default="locked")
    p.add_argument(
        "--profile", type=Path, help="JSON profile for indoor or daylight scenes"
    )
    p.add_argument(
        "--lighting",
        type=Path,
        help="Linear HDR panorama for G10 (defaults to HDR background)",
    )
    p.add_argument(
        "--frames", type=int, help="Frame count, defaults to length of tracks"
    )
    p.add_argument(
        "--background-start",
        type=int,
        help="First frame of a moving plate, defaults to track start",
    )
    p.add_argument(
        "--frozen-light",
        type=Path,
        help="Control only. Use the prior daylight plate and lighting pose",
    )
    p.add_argument(
        "--shade", action="store_true", help="Block direct sun at the presenter"
    )
    p.add_argument(
        "--ground-bounce",
        action="store_true",
        help="Trees only. Add lower-hemisphere RGB on dark knit and hair",
    )
    p.add_argument(
        "--refine",
        choices=("source", "edges", "shared", "rim", "color"),
        help="Cumulative scene refinements with a calibrated G10 profile and HDR.",
    )
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = p.parse_args(argv)
    if args.out.suffix.lower() != ".mp4" or any(
        args.out.resolve() == v.resolve()
        for k, v in vars(args).items()
        if k != "out" and isinstance(v, Path)
    ):
        p.error("Choose a separate MP4 output")
    if args.skin == "G10" and args.lighting is None:
        if args.background.suffix.lower() != ".hdr":
            p.error("G10 needs --lighting when using a prepared plate")
        args.lighting = args.background
    if args.background_start is not None and args.background_start < 0:
        p.error("Background start must be nonnegative")
    return args


def color(raw, device):
    return torch.as_tensor(raw, device=device).permute(2, 0, 1)[None].float() / 255


def aligned(path, info):
    other = media.probe(path)
    if media.dimensions(other) != media.dimensions(info) or media.rate(
        other
    ) != media.rate(info):
        raise ValueError(f"Size or frame rate mismatch for {path}")
    return other


def plates(stack, args, info, profile, start, count):
    suffix = args.background.suffix.lower()
    size = media.dimensions(info)
    if suffix in {".hdr", ".png", ".jpg", ".jpeg"}:
        if args.background_start is not None:
            raise ValueError("--background-start applies to video only")
        if suffix == ".hdr":
            frame = media.project(args.background, size, profile)
        else:
            frame = cv2.imread(str(args.background))
        if frame is None or frame.shape[:2] != size[::-1]:
            raise ValueError("Prepared background must match the foreground dimensions")
        plate = linear(color(frame, args.device))
        reflected = plate
        if args.frozen_light:
            original = cv2.imread(str(args.frozen_light))
            if original is None or original.shape != frame.shape:
                raise ValueError("Control plate size mismatch")
            reflected = linear(color(original, args.device))
        env = blur(reflected, 29)
        for _ in range(count):
            yield plate, env
    else:
        first = start if args.background_start is None else args.background_start
        bg = aligned(args.background, info)
        stream = stack.enter_context(media.decode(args.background, bg, first, count))
        for raw in stream:
            plate = linear(color(raw, args.device))
            yield plate, blur(plate, 29)


def verify(out, expected, masks, a, index):
    opaque = (masks.face[0, 0] > 0.99) & (a[0, 0] == 1)
    count = int(opaque.sum())
    if not count or ((out != expected).any(-1) & opaque).any():
        raise ValueError(f"Missing or changed opaque face at frame {index}")
    return count


@torch.inference_mode()
def render(args):
    params = json.loads(args.profile.read_text()) if args.profile else {}
    scene = params.pop("daylight", None)
    profile = Indoor(**params)
    info = media.probe(args.fg)
    size = media.dimensions(info)
    if args.refine and (
        scene is None
        or args.skin != "G10"
        or args.frozen_light
        or args.shade
        or args.ground_bounce
    ):
        raise ValueError(
            "Refinement requires Trees B or another aligned G10 profile with direct light"
        )
    sun = None
    if scene is not None:
        if not args.lighting or args.background.suffix.lower() != ".png":
            raise ValueError("Daylight requires a prepared PNG and --lighting HDR")
        if args.frozen_light and (args.shade or args.ground_bounce):
            raise ValueError("Keep the frozen control independent of shade and bounce")
        sun = daylight.prepare(scene, profile, args, size)
    elif args.frozen_light or args.shade or args.ground_bounce:
        raise ValueError("Outdoor options require a daylight profile")
    if any(v % 2 for v in size) or media.rate(info) <= 0:
        raise ValueError("Expected even dimensions and positive frame rate")
    alpha = aligned(args.alpha, info)
    geo = Geometry.load(
        args.tracks, args.normals or args.tracks, size, media.rate(info)
    )
    count = len(geo.face) if args.frames is None else args.frames
    geo.validate(count)
    first = geo.start
    device = args.device
    rng = torch.Generator(device=device).manual_seed(1)

    def streams(stack):
        frames = stack.enter_context(media.decode(args.fg, info, first, count))
        masks = stack.enter_context(
            media.decode(args.alpha, alpha, first, count, alpha=True)
        )
        return frames, masks

    def mask(frame):
        return torch.as_tensor(frame, device=device)[None, None].float() / 255

    correction = None
    if args.skin != "locked":
        env = None
        if args.skin == "G10":
            env = (
                sun.skin
                if sun is not None
                else light.panorama(args.lighting, profile, device)
            )
        with ExitStack() as stack:
            step = max(1, count // 24)
            samples = (
                (i, color(f, device), mask(a))
                for i, (f, a) in enumerate(zip(*streams(stack)))
                if i % step == 0
            )
            correction = light.fit(samples, geo, env)

    protected = hashlib.sha256()
    features = hashlib.sha256()
    feature_count = 0
    active = args.refine if correction is not None else None
    finish = None
    if active in ("rim", "color"):
        finish = response.Response.from_hdr(
            light.read_hdr(args.lighting), profile, sun.direction
        )
    covered = 0
    with (
        media.encode(args.fg, args.out, info, first, count) as writer,
        ExitStack() as stack,
    ):
        frames, alphas = streams(stack)
        backgrounds = plates(stack, args, info, profile, first, count)
        for i, (raw, window, bg) in enumerate(
            zip(frames, media.window(map(mask, alphas), count), backgrounds)
        ):
            a = matte(*window)
            fg = color(raw, device)
            masks = regions(
                geo, i, fg, a, fabric=args.ground_bounce or finish is not None
            )
            normals = geo.surface(i, fg)
            shared = (
                refine.incident(normals, a, sun.direction)
                if active in ("shared", "rim", "color")
                else None
            )
            if correction is None:
                reference = linear(fg)
                expected = torch.as_tensor(raw, device=device)
            else:
                reference = correction.apply(
                    raw,
                    fg,
                    normals,
                    masks,
                    cleanup=bool(active),
                    shared=shared,
                    tint=finish if active == "color" else None,
                )
                expected = (
                    ((reference[0].permute(1, 2, 0).clamp(0, 1) ** (1 / 2.2)) * 255)
                    .round()
                    .byte()
                )
            out = composite(
                fg,
                a,
                *bg,
                normals,
                masks,
                reference,
                profile,
                rng,
                sun,
                cleanup=bool(active),
                raw_alpha=window[1]
                if active in ("edges", "shared", "rim", "color")
                else None,
                finish=finish,
                shared=shared,
            )
            covered += verify(out, expected, masks, a, i + first)
            if sun is not None:
                core = (masks.face[0, 0] > 0.99) & (a[0, 0] == 1)
                protected.update(out[core].cpu().numpy().tobytes())
            if active:
                fixed = masks.protected[0, 0].bool() & core
                locked = out[fixed]
                if not len(locked) or not torch.equal(
                    locked, torch.as_tensor(raw, device=device)[fixed]
                ):
                    raise ValueError(
                        f"Missing or altered eyes or lips at frame {first + i}"
                    )
                features.update(locked.cpu().numpy().tobytes())
                feature_count += len(locked)
            writer.write(out.cpu().numpy().tobytes())
    return {
        **(
            {
                (
                    "room_direction" if scene.get("room") else "sun_direction"
                ): sun.direction.tolist(),
                "direct": sun.visible,
                "reflection": args.ground_bounce,
                "control": bool(args.frozen_light),
                "protected_sha256": protected.hexdigest(),
            }
            if sun
            else {}
        ),
        **(
            {
                "refine": active,
                "original_eye_lip_pixels": feature_count,
                "eye_lip_sha256": features.hexdigest(),
            }
            if active
            else {}
        ),
        **(
            {"rim_strength": finish.strength, "rim_bgr": finish.source.tolist()}
            if finish is not None
            else {}
        ),
        "skin": args.skin if correction else "locked",
        "start": first,
        "frames": count,
        "fps": str(media.rate(info)),
        "opaque_face_pixels": covered,
        "changed_before_encoding": 0,
    }


def main(argv):
    print(json.dumps(render(parse(argv))))
