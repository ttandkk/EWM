"""Shared evaluation argument definitions; importing help needs only the standard library."""
from __future__ import annotations

from .constants import PREDICTION_KINDS
import argparse
from pathlib import Path

from .rgb_ood import FIXED_MODES
from ..collection.protocol import COLLECTION_TASKS
from ..collection.sampling import TASKS as SUITE_TASKS
from ..protocols.evaluation_protocol import CONDITIONS as SINGLE_CONDITIONS
from ..protocols.dynamic_evaluation import CONDITIONS as SUITE_CONDITIONS, DEFAULT_CONDITIONS
from ..protocols.execution import DEFAULT_PROFILE, PROFILES
from ..protocols.suite import DEFAULT_SUITE
from ..protocols.ood_protocol import BACKGROUND_VERSION, BACKGROUND_PROFILES


SINGLE_TASK_DESCRIPTION = """Closed-loop benchmark evaluation against an independent policy service.

Task definitions are shipped with the suite. A training export may be supplied
for additional provenance checks, but no model configuration is read here.
"""


def build_parser(app_launcher=None):
    parser = argparse.ArgumentParser(description=SINGLE_TASK_DESCRIPTION)
    parser.add_argument("--task", choices=COLLECTION_TASKS, required=True)
    parser.add_argument("--checkpoint-dir", type=Path, help=argparse.SUPPRESS)
    parser.add_argument("--suite", default=DEFAULT_SUITE)
    parser.add_argument("--execution-profile", choices=tuple(PROFILES), default=DEFAULT_PROFILE)
    parser.add_argument("--background-profile", choices=BACKGROUND_PROFILES, default=BACKGROUND_VERSION)
    parser.add_argument("--policy-url", help="WebSocket policy endpoint; model runs in its own environment")
    parser.add_argument("--dataset-dir", type=Path)
    parser.add_argument("--ready-file", type=Path)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--scene-manifest", type=Path, help="Reuse an exact --plan-only JSON scene list")
    parser.add_argument("--plan-only", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--condition", choices=SINGLE_CONDITIONS, default="id")
    parser.add_argument("--policy-mode", choices=tuple(PREDICTION_KINDS), default="joint",
                        help="Legacy server mode; versioned services declare their mode in hello")
    parser.add_argument("--trials", type=int, default=50)
    parser.add_argument("--max-steps", type=int, help="Fixed task limit from the selected suite; override only with --interface-only")
    parser.add_argument("--sampling-steps", type=int, default=4)
    parser.add_argument("--execution-horizon", "--action-chunk-size", type=int, default=10)
    parser.add_argument("--min-execution-steps", type=int, default=None,
                        help="Minimum actions per active continuous plan; 1 restores immediate switching")
    parser.add_argument("--checkpoint-step", type=int)
    parser.add_argument("--seed", type=int, default=10000)
    parser.add_argument("--scene-seed", type=int, default=20280002)
    parser.add_argument("--decode-predicted-events", action="store_true")
    parser.add_argument("--record-predictions", action=argparse.BooleanOptionalAction, default=None,
                        help="Record RGB/event latents and decode used predictions after each trial (default)")
    parser.add_argument("--predicted-event-threshold", type=float, default=1/30)
    parser.add_argument("--predicted-event-min-neighbors", type=int, default=2)
    parser.add_argument("--profile-timing", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--latency-aware", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--latency-controller", choices=("serial", "buffered", "continuous"), default=None,
                        help="continuous keeps inferring and switches after the minimum actions; execution-horizon only controls serial/buffered")
    parser.add_argument("--pathtracing-spp", type=int)
    parser.add_argument("--interface-only", action="store_true")
    parser.add_argument("--rgb-ood-mode", choices=tuple(FIXED_MODES), default="clean",
                        help="Existing stack RGB-only ablations; not physical lighting/exposure OOD")
    if app_launcher is None:
        parser.add_argument("--device", default="cpu")
        parser.add_argument("--headless", action="store_true")
        parser.add_argument("--enable_cameras", action="store_true")
    else:
        app_launcher.add_app_launcher_args(parser)
    parser.set_defaults(device="cpu", speed_ood="none", conveyor_speed=None, conveyor_speed_range=None)
    return parser


def suite_parser():
    p = argparse.ArgumentParser(description='Plan and run the versioned eight-task suite against independent services.')
    p.add_argument('--output-dir', type=Path, required=True)
    p.add_argument('--dataset-root', type=Path)
    endpoints = p.add_mutually_exclusive_group()
    endpoints.add_argument('--policy-url', help='one multitask policy service')
    endpoints.add_argument('--policy-map', type=Path, help='JSON mapping task to WebSocket endpoint')
    p.add_argument('--tasks', nargs='+', choices=SUITE_TASKS, default=list(SUITE_TASKS))
    p.add_argument('--conditions', nargs='+', choices=SUITE_CONDITIONS, default=list(DEFAULT_CONDITIONS))
    p.add_argument('--suite', default=DEFAULT_SUITE)
    p.add_argument('--execution-profile', choices=tuple(PROFILES), default=DEFAULT_PROFILE)
    p.add_argument('--background-profile', choices=BACKGROUND_PROFILES, default=BACKGROUND_VERSION)
    p.add_argument('--plan-only', action='store_true')
    p.add_argument('--preflight', action='store_true', help='validate service contracts and write scenes without a GPU')
    p.add_argument('--trials', type=int, default=50)
    p.add_argument('--scene-seed', type=int, default=20280002)
    p.add_argument('--seed', type=int, default=10000)
    p.add_argument('--execution-horizon', type=int, default=10)
    p.add_argument('--min-execution-steps', type=int)
    p.add_argument('--sampling-steps', type=int, default=4)
    p.add_argument('--record-predictions', action=argparse.BooleanOptionalAction, default=None)
    p.add_argument('--latency-controller', choices=('serial', 'buffered', 'continuous'))
    p.add_argument('--latency-aware', action=argparse.BooleanOptionalAction, default=True)
    p.add_argument('--interface-only', action='store_true')
    p.add_argument('--max-steps', type=int)
    return p
