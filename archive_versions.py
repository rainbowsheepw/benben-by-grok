#!/usr/bin/env python3
"""笨笨版本存档：生成 archive/vX.Y.Z/MANIFEST.md + 文件哈希清单。
用法: python3 archive_versions.py [版本...]  不带参数=全部已知版本
规范: 每版交付必须跑本脚本生成存档；权重/数据集只记哈希+路径不复制。"""
import hashlib, json, os, sys, datetime
ROOT=os.path.dirname(os.path.abspath(__file__))
# 版本 -> (日期, 改动说明, 关键指标, 文件glob模式)
VERSIONS={
 "v0.1":("2026-12-24","到达BC","成功100% 误差0.3cm",["*v0.1*","*v01*"]),
 "v0.2":("2026-12-24","真摩擦抓取BC+DAgger","抓66% 放28%",["*v0.2*","*v02*"]),
 "v0.3":("2026-12-24","防滑","抓90% 放54%",["*v0.3*","*v03*"]),
 "v0.4":("2026-12-25","俯视视觉(后废弃)","抓82% 放34%",["*v0.4*","*v04*"]),
 "v0.5":("2026-12-25","腕部视觉+障碍","92/54/接触38%",["*v0.5*","*v05*"]),
 "v0.6":("2026-12-25","简单可解障碍+域随机化","92/54/0%",["*v0.6*","*v06*"]),
 "v0.6.1":("2026-12-25","相机v3单模型","98/72/4% DR98/60/2%",["*v0.6.1*","*v061*","*camera_v3*","camera_check_v3*"]),
 "v0.7":("2026-12-26","技能拆分10技能","组合链88/58/8%",["skills_v07.py","metrics_v0.7.json","skill_models_v0.7.pkl","*v0.7_*","*v07_*","eval_*v07.py","train_v07.py"]),
 "v0.7.1":("2026-12-26","修carry滑脱","94/64/8%",["*v071*","*v0.7.1*"]),
 "v0.7.2":("2026-12-26","hold夹PCB厚度面","夹板流程93.1%",["*v072*","*v0.7.2*"]),
 "v0.7.3":("2026-12-26","深横纹垫+空中视觉v4+失败态DAgger","96/64/2% DR96/50/2%",["*v073*","*v0.7.3*","wrist_camera_v4.py","calibrate_v4.py"]),
 "v0.7.4":("2026-12-26","精度专项+home观察位","98/90/0% DR96/80/2%",["*v074*","*v0.7.4*"]),
 "v0.7.5":("2026-12-26","四种搬运+pitch修复","98/94/2% DR96/88/2%",["*v075*","*v0.7.5*"]),
 "v0.7.6":("2026-12-26","座位深度扫描定版1.4cm","DR滑脱41→29%",["*v076*","*v0.7.6*"]),
 "v0.7.7":("2026-12-26","双目初版(不对称,已被v0.7.8取代)","测距MAE1.50cm 持物50%",["*v077*","*v0.7.7*"]),
 "v0.7.8":("2026-12-26","双目对称3cm基线返工","测距MAE1.05cm DR持物38% 标准46%",["*v078*","*v0.7.8*"]),
 "v0.7.9":("2026-12-27","失败归因+抓取Z偏置+0.5cm定版，挂载锁定v0.7.8，座位1.4cm不动","grasp_air标准50% DR40%，组合链100/94/0、DR98/80/4",["skills_v079.py","wrist_stereo_v079.py","exp_v079.py","diag_fail_v079.py","analyze_fail_v079.py","eval_chain_v079.py","metrics_v0.7.9.json"]),
 "v0.7.10":("2026-12-27","异形物体形状感知（v0.8感知前置，RL未启动）","主轴误差中位0.25° 长宽误差约2mm 抓取候选在足迹内100% 遮挡双视角融合主轴10.2°→2.8°",["shape_perception_v0710.py","eval_v0710.py","metrics_v0.7.10.json","shape_check_v0710.png"]),
}
import glob
def sha(p):
    h=hashlib.sha256()
    with open(p,'rb') as f:
        for c in iter(lambda:f.read(1<<20),b''): h.update(c)
    return h.hexdigest()[:16]
def archive(ver):
    date,desc,metric,pats=VERSIONS[ver]
    files=sorted({os.path.basename(p) for pat in pats for p in glob.glob(os.path.join(ROOT,pat)) if os.path.isfile(p)})
    d=os.path.join(ROOT,"archive",ver); os.makedirs(d,exist_ok=True)
    lines=[f"# 笨笨 {ver} 存档","",f"- 日期: {date}",f"- 改动: {desc}",f"- 关键指标: {metric}",
           f"- 存档生成: {datetime.date.today()}","- 回滚: 见 archive/README.md，`python3 rollback.py "+ver+"`","",
           "| 文件 | 大小 | sha256前16 |","|---|---|---|"]
    for fn in files:
        p=os.path.join(ROOT,fn)
        lines.append(f"| {fn} | {os.path.getsize(p)} | {sha(p)} |")
    if not files: lines.append("| (无匹配文件) | | |")
    open(os.path.join(d,"MANIFEST.md"),"w").write("\n".join(lines)+"\n")
    print(ver,len(files),"files")
if __name__=="__main__":
    for v in (sys.argv[1:] or list(VERSIONS)): archive(v)
