"""
S1000 OBJ → T1000 USD converter using Isaac Sim's asset converter.

Combines S1000_Body.obj + motor OBJ files into a single USD.

Usage:
    isaac_run scripts/convert_obj_to_usd.py

Output:
    ~/Inha_Isaac/drone_ca/assets/t1000.usd
"""

import os, sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from isaacsim import SimulationApp
simulation_app = SimulationApp({"headless": True})

import asyncio
import omni
import omni.kit.asset_converter as converter

SRC_DIR  = os.path.expanduser("~/Inha_UE5/drone_model")
DST_DIR  = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "assets"))
os.makedirs(DST_DIR, exist_ok=True)

OBJ_FILES = {
    "S1000_Body.obj":       "s1000_body.usd",
    "motor&prop ccw.obj":   "motor_ccw.usd",
    "motor&prop cw.obj":    "motor_cw.usd",
}


async def convert_one(src: str, dst: str) -> bool:
    task_manager = converter.get_instance()
    ctx = converter.AssetConverterContext()
    ctx.ignore_materials    = False
    ctx.ignore_camera       = True
    ctx.ignore_light        = True
    ctx.export_physics      = False
    ctx.merge_all_meshes    = False
    task = task_manager.create_converter_task(src, dst, None, ctx)
    ok = await task.wait_until_finished()
    if not ok:
        print(f"[convert] FAILED {src}: {task.get_error_message()}")
    return ok


async def main():
    results = {}
    for obj_name, usd_name in OBJ_FILES.items():
        src = os.path.join(SRC_DIR, obj_name)
        dst = os.path.join(DST_DIR, usd_name)
        if not os.path.isfile(src):
            print(f"[convert] SKIP (not found): {src}")
            continue
        print(f"[convert] {obj_name} → {usd_name}")
        results[usd_name] = await convert_one(src, dst)

    # Compose a master USD that references all parts
    _write_master_usd(DST_DIR, results)
    print("[convert] Done. Output: assets/t1000.usd")


def _write_master_usd(dst_dir: str, results: dict):
    """Write a minimal USDA that references body + motors as sub-prims."""
    lines = ['#usda 1.0', '(', '    defaultPrim = "T1000"', ')', '']
    lines.append('def Xform "T1000" {')

    if results.get("s1000_body.usd"):
        lines += [
            '    def "Body" (',
            '        prepend references = @./s1000_body.usd@',
            '    ) {}',
        ]

    # 8 motor positions for octocopter X-frame, arm length ~0.55 m
    import math
    arm = 0.55
    for i, angle_deg in enumerate(range(0, 360, 45)):
        rad = math.radians(angle_deg)
        x, y = arm * math.cos(rad), arm * math.sin(rad)
        src  = "motor_ccw.usd" if i % 2 == 0 else "motor_cw.usd"
        if results.get(src):
            lines += [
                f'    def Xform "Motor_{i}" {{',
                f'        double3 xformOp:translate = ({x:.4f}, {y:.4f}, 0.05)',
                f'        uniform token[] xformOpOrder = ["xformOp:translate"]',
                f'        def "Mesh" (',
                f'            prepend references = @./{src}@',
                f'        ) {{}}',
                '    }',
            ]

    lines += ['}', '']

    out = os.path.join(dst_dir, "t1000.usd")
    with open(out, "w") as f:
        f.write("\n".join(lines))


asyncio.get_event_loop().run_until_complete(main())
simulation_app.close()
