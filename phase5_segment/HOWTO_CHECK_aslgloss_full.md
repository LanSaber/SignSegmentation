# How2Sign 全量 ASL-gloss 分割 — 检查指南

启动时间:2026-06-12 21:46(无头 `setsid nohup`,关终端不受影响)
驱动脚本:`phase5_segment/run_full_aslgloss_pipeline.sh`(可重入,断了重跑会跳过已完成部分)

## 一条命令看总体状态
```bash
cd /home/nyuair/junyi/chatsign/phase5_segment
LOG=$(cat .last_full_aslgloss_log)        # 当次日志路径
ls state/aslgloss_full/                    # 看到哪些 .done
tail -30 "$LOG"                            # 看最新进度
pgrep -af 'run_full_aslgloss_pipeline|convert_how2sign_aslgloss|segment_alignment'  # 还在跑吗
```

## 阶段与产物

**Stage 1 — ASL-gloss 提取**(env: base,约 12 分钟)
- 产物:`/home/nyuair/junyi/code/SpaMo_h2s/preprocess/how2sign_aslgloss_full/{train,val,test}_info_ml.npy`
  - `text` = 大写 ASL gloss(多词用 `_` 合并,无标点),`original_text` = 原英文,fileid/start/end 不变。
- 完成标志:`state/aslgloss_full/stage1.done`

**Stage 3 — 分割**(env: spamo,GPU0,数小时;train 31165 / val 1741 / test 2357,共 35263 条)
- 产物:`phase5_segment/outputs/seg_aslgloss_full/{train,val,test}/segmentation_log.{json,txt}`
- 每个 split 完成标志:`state/aslgloss_full/seg_{split}.done`
- 全部完成:`state/aslgloss_full/ALL.done`

> ckpt 固定为:`SpaMo_h2s/logs/2026-04-17T00-32-43_how2sign_contrastive_single/.../bleu4=21.81.ckpt`
> config:`configs/how2sign_aslgloss_full.yaml`

## 看结果对不对(每条:词数==段数,多词/连字符 gloss 各一段)
```bash
cd /home/nyuair/junyi/chatsign/phase5_segment
python3 - <<'PY'
import json
for sp in ["train","val","test"]:
    p=f"outputs/seg_aslgloss_full/{sp}/segmentation_log.json"
    try: d=json.load(open(p))
    except FileNotFoundError: print(sp,"未完成"); continue
    rows=d if isinstance(d,list) else d.get("results",d)
    bad=[e for e in rows if len((e.get("text","")).split())!=len(e.get("segments",[]))]
    print(f"{sp}: {len(rows)} 句, 词数!=段数 的 {len(bad)} 句")
PY
```

## 如果中途断了 / 要续跑
```bash
cd /home/nyuair/junyi/chatsign/phase5_segment
TS=$(date +%Y%m%d_%H%M%S)
setsid nohup ./run_full_aslgloss_pipeline.sh > logs/full_aslgloss_${TS}.log 2>&1 < /dev/null &
echo logs/full_aslgloss_${TS}.log > .last_full_aslgloss_log
```
已完成的 split 会自动跳过(靠 `state/aslgloss_full/*.done`)。

## 重要前提:特征盘挂载(sshfs)
特征通过 sshfs 从 118 读:`/home/nyuair/118-spamo`(→ `chatsign@10.224.36.118:/home/chatsign/data/data-003/spamo`)。
**重启后会掉**,Stage 3 读不到特征就会每条 SKIP。重挂:
```bash
sshfs chatsign@10.224.36.118:/home/chatsign/data/data-003/spamo /home/nyuair/118-spamo \
  -o reconnect,ServerAliveInterval=15,ServerAliveCountMax=3,ro
# 验证
ls /home/nyuair/junyi/code/SpaMo_h2s/assets/how2sign/spa_features/clip-vit-large-patch14_feat_How2Sign/train | head
```
