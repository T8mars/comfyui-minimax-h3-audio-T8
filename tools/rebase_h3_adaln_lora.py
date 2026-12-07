#!/usr/bin/env python3
"""Inspect or publish a MiniMax H3 AdaLN LoRA rebased to an explicit checkpoint."""
import argparse
import json
from pathlib import Path
import sys
from types import ModuleType

# An offline CLI should not start the ComfyUI plugin or import CUDA.
_ROOT=Path(__file__).resolve().parents[1]
_PACKAGE="_t8_h3_offline_projection"
if _PACKAGE not in sys.modules:
    pkg=ModuleType(_PACKAGE)
    pkg.__path__=[str(_ROOT/"h3_t8")]
    sys.modules[_PACKAGE]=pkg

import torch
from safetensors import SafetensorError
from _t8_h3_offline_projection.adaln_lora_rebase import analyze, write_projection


def _report(result,path):
    def text():
        return json.dumps(result,ensure_ascii=False,allow_nan=False,indent=2)+"\n"
    if path:
        with path.open("x",encoding="utf-8",newline="\n") as stream:
            stream.write(text())
    sys.stdout.write(text())


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("adapter",type=Path,help="original LoRA safetensors")
    parser.add_argument("--source-base",type=Path,required=True)
    parser.add_argument("--target-base",type=Path,required=True)
    parser.add_argument("--report",type=Path,help="optional new JSON report; never overwritten")
    parser.add_argument("--output",type=Path,help="new output; requires the prior dry-run SHA")
    parser.add_argument("--expect-plan",help="exact plan_sha256 printed by dry-run")
    parser.add_argument("--max-relative",type=float,default=0.20,help="max per-module sampled output and dynamic relative error (fraction)")
    parser.add_argument("--rcond",type=float,default=1e-5,help="relative SVD cutoff")
    parser.add_argument("--fp32-a",action="store_true",help="store fitted A with float32 precision instead of retaining its dtype")
    parser.add_argument("--hash-checkpoints",action="store_true",help="read full checkpoint hashes and bind exact target file in published metadata")
    parser.add_argument("--threads",type=int,default=4,help="CPU threads for the projection")
    args=parser.parse_args(argv)
    if bool(args.output)!=bool(args.expect_plan):
        parser.error("--output and --expect-plan must be used together; omit both for dry-run")
    if args.threads<1:
        parser.error("--threads must be positive")
    if args.report and (args.report.exists() or args.report.is_symlink()
                        or args.output and args.report.resolve()==args.output.resolve()):
        parser.error("--report must be a separate new file")
    torch.set_num_threads(args.threads)
    try:
        plan=analyze(args.adapter,args.source_base,args.target_base,rcond=args.rcond,
                     max_relative=args.max_relative,fp32_a=args.fp32_a,hash_checkpoints=args.hash_checkpoints)
        result=plan.report
        if args.output:
            if not plan.report["publishable"]:
                _report(result,args.report)
                return 2
            result=write_projection(plan,args.output,args.expect_plan)
        _report(result,args.report)
        return 2 if result["state"]=="incompatible" else 0
    except (OSError,ValueError,RuntimeError,SafetensorError) as error:
        error_result={"state":"error","error_type":type(error).__name__,"error":str(error)}
        try:
            _report(error_result,args.report)
        except OSError:
            _report(error_result,None)
        return 2


if __name__=="__main__":
    raise SystemExit(main())
