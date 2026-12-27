#!/usr/bin/env python3
"""回滚/核验任意版本: python3 rollback.py v0.7.4 [--eval]
核验该版存档文件存在且哈希一致；--eval 打印该版评估入口命令（不自动跑长评估）。
旧版本文件从不删除，回滚=用该版 skills/metrics/模型文件运行，无需覆盖当前文件。"""
import hashlib,os,sys
ROOT=os.path.dirname(os.path.abspath(__file__))
EVAL={"v0.7":"eval_video_v07.py","v0.7.4":"eval_v074.py","v0.7.5":"eval_v075.py",
"v0.7.6":"scan_air_v076.py","v0.7.7":"validate_stereo_v077.py","v0.7.8":"eval_v078.py","v0.7.9":"exp_v079.py","v0.7.10":"eval_v0710.py"}
def sha(p):
    h=hashlib.sha256()
    with open(p,'rb') as f:
        for c in iter(lambda:f.read(1<<20),b''): h.update(c)
    return h.hexdigest()[:16]
ver=sys.argv[1] if len(sys.argv)>1 else None
if not ver: print("用法: python3 rollback.py <版本> [--eval]"); sys.exit(1)
man=os.path.join(ROOT,"archive",ver,"MANIFEST.md")
if not os.path.exists(man): print("无存档:",ver); sys.exit(1)
ok=bad=0
for line in open(man):
    if line.startswith("| ") and "文件" not in line and "---" not in line and "无匹配" not in line:
        fn,_,h=[x.strip() for x in line.strip().strip("|").split("|")]
        p=os.path.join(ROOT,fn)
        if os.path.exists(p) and sha(p)==h: ok+=1
        else: bad+=1; print("缺失/哈希不符:",fn)
print(f"{ver}: {ok} 文件完好, {bad} 异常")
if "--eval" in sys.argv:
    print("评估入口:",EVAL.get(ver,"见该版 MANIFEST 文件清单中的 eval_*.py"))
