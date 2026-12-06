# fig2ppt — 图片转可编辑 PPTX（免费本地流水线）

把**位图**（PNG/JPEG/WebP）重建为 **PowerPoint 里可继续编辑的图形与文字**，或 **SVG/AI 矢量**。
全程离线、零费用、无限次。

对标 `yrui-cmd/cell_su7`（MIT 客户端 + 付费云端路径识别，约 1 元/张）的收费环节，用开源件完全替换。

## 为什么免费

那个付费环节是「图片 → 矢量路径」的云端识别 API。这个链条上每一步都有免费开源替代：



## 去字与线条接回（实测）

去字后端用「填充色是否等于周围背景色」评分，线条接回用「连续性」（沿原线走向采样，检查去字后是否还在）评分。

**去字后端**（3 图 13 段文字）：

| 后端 | 填充一致 | 平均色差 |
| --- | --- | --- |
| **`smart`（默认）** | **13/13** | **0.0** |
| `cv2` | 12/13 | 3.8 |
| `lama` | 11/13 | 9.2 |

**线条接回**（5 张专项测试图：斜线 / 曲线 / 交叉双线 / 曲线+斜线相交 / 平行线）：

| 测试图 | 连续性 | 冗余率 |
| --- | --- | --- |
| line01 斜线 | 1.00 | 1.00 |
| line02 曲线 | 1.00 | 1.63 |
| line03 双线交叉 | 1.00 | 1.03 |
| line04 曲线+斜线相交 | 1.00 | 1.43 |
| **平均** | **1.00** | **1.29** |

连续性 1.00 = 线完整穿过文字区；冗余率 1.29 = 补回的线像素是原可见部分的 1.29 倍（含被文字遮住的那段，属正常）。

**接回逻辑怎么做的**（`line_restore.py`）：

1. 文字框外扩取邻域，找出非背景像素（线）
2. **按颜色分组**再做连通域 —— 两条不同色的线交叉时会连成一团，不分组就会整段被丢弃
3. 每个片段用 PCA 得到方向与笔画粗细；同色相邻碎片合并
4. 片段两两配对：颜色相近 + 同向 + 分处文字两侧 + **偏移方向须与线方向一致**（挡掉平行线误配）
5. 合并拟合：残差小走直线（`cv2.fitLine`），残差大走二次曲线
6. 多尺度框各试一次，按「中点 + 方向 + 颜色」去重，避免重复绘制

## 技术栈与许可

| 环节 | 免费替代 | 许可 | 设备 |
| --- | --- | --- | --- |
| 位图 → 矢量路径 | [vtracer](https://github.com/visioncortex/vtracer) | MIT | CPU |
| 文字检测 | [RapidOCR](https://github.com/RapidAI/RapidOCR) | Apache-2.0 | **GPU（DirectML）** |
| 文字擦除 | **自研 `smart`**（背景填充 + 线条接回） | 本项目 | CPU |
| 备选去字 | OpenCV Telea / [LaMa](https://github.com/advimman/lama) ONNX | Apache-2.0 | CPU |
| 生成 PPTX | [python-pptx](https://github.com/scanny/python-pptx) | MIT | CPU |

**图片不上传**：涉密数据、未发表成果、审稿中的图都能放心跑。

## 安装

```powershell
cd figure-vector-free   # 你 clone 下来的目录

uv venv .venv --python 3.12
uv pip install --python .\.venv\Scripts\python.exe `
  vtracer rapidocr-onnxruntime opencv-python-headless python-pptx `
  svgpathtools pillow numpy pymupdf

# 可选：高质量去字（LaMa，需 torch，约 250MB + 205MB 权重）
uv pip install --python .\.venv\Scripts\python.exe simple-lama-inpainting
node .\download_lama.js ".\.cache\hub\checkpoints\big-lama.pt"
```

## 用法

### 单文件

```powershell
$env:PYTHONIOENCODING='utf-8'
.\.venv\Scripts\python.exe .\fig2ppt.py 图.png -o 图.pptx
```

产物：

| 文件 | 说明 |
| --- | --- |
| `图.pptx` | 原生可编辑：图形 = Freeform，文字 = 独立文本框 |
| `图.svg` | 矢量中间件，可直接进 Illustrator / Inkscape |
| `图_cleaned.png` | 去字后的图 |
| `图_compare.png` | 原图 / 去字 / 矢量化 三格对比 |
| `图_text-manifest.json` | 每段文字的 bbox、置信度、原始 OCR |

### 批量

```powershell
.\.venv\Scripts\python.exe .\fig2ppt.py --batch .\samples -o .\out --colors 24
```

产出 `batch-report.md`（汇总 + 需校对清单 + 明细）+ `batch-report.csv` + 每张图的对比图。

**并发**（默认自动，6 进程 × 每进程 2 ORT 线程）：

```powershell
# 默认：自动选 6 进程
.\.venv\Scripts\python.exe .\fig2ppt.py --batch .\图片夹 -o .\输出

# 手动指定
.\.venv\Scripts\python.exe .\fig2ppt.py --batch .\图片夹 -o .\输出 --jobs 4 --ort-threads 4
```

实测 40 张图（16 核机器）：

| 并发配置 | 墙钟 | 加速 |
| --- | --- | --- |
| `--jobs 1`（顺序） | 24.8 s | 1.00x |
| `--jobs 2 --ort-threads 8` | 18.4 s | 1.35x |
| `--jobs 4 --ort-threads 4` | 14.1 s | 1.76x |
| **`--jobs 6 --ort-threads 2`（默认）** | **13.5 s** | **1.84x** |
| `--jobs 8 --ort-threads 2` | 13.7 s | 1.81x |

⚠ **并发调参的关键**：必须在**父进程派生之前**设 `OMP_NUM_THREADS=1` 等变量，否则每个子进程各开满核数的 BLAS 线程，实测多进程反而**慢 10 倍**（2 进程 0.08x）。脚本已自动处理，但若你自己调用 `process_one` 做并发，需要照做。

### 校对（OCR 不是 100% 准，这一步决定成品质量）

```powershell
# 1) 导出校对表
.\.venv\Scripts\python.exe .\fig2ppt.py 图.png --review-dump

# 2) 打开 图_review.csv，在 text_yours 列填正确文字
#    （utf-8-sig，WPS/Excel 直接双击不乱码；留空 = 用自动结果）

# 3) 回填
.\.venv\Scripts\python.exe .\fig2ppt.py 图.png -o 图.pptx --apply-review .\图_review.csv
```

### 参数

| 选项 | 默认 | 说明 |
| --- | --- | --- |
| `--colors N` | 32 | 量化色数。多色图 48~64，线条图 8~16 |
| `--speckle N` | 4 | 噪点过滤像素。扫描件 8，精细 1~2 |
| `--inpaint` | auto | `auto`/`smart` = 背景填充+线条接回（推荐）；`cv2` 快但会糊；`lama` 需权重，纹理背景用 |
| `--no-ocr` | 关 | 图里没字时加快一倍 |
| `--svg-only` | 关 | 只出 SVG |
| `--max-dim N` | 4000 | 超大图先等比缩小 |
| `--recursive` | 关 | 批量递归子目录 |
| `--force` | 关 | 批量重跑已有产物 |
| `--jobs N` / `-j` | 自动 | 批量并发进程数（默认 6） |
| `--ort-threads N` | 自动 | 每进程 ORT 线程（多进程时默认 2） |

### 推荐组合

| 图的类型 | 参数 |
| --- | --- |
| 流程图 / 方框箭头 | 默认即可（`smart` 自动处理，线条会接回） |
| 统计图（多色块） | `--colors 48 --speckle 1` |
| 带文字通路图 | 默认 + 校对（`--review-dump`） |
| 扫描件 / 有噪点 | `--colors 32 --speckle 8` |
| 照片 / 渐变纹理背景 | `--inpaint lama`（需先下权重） |

## 实测性能（本机 16 核 / RTX 3080 Ti / Windows）

| 场景 | 耗时 | 产物 |
| --- | --- | --- |
| 900×600 流程图，完整流水线（单图） | 2.4 s | 14 个 Freeform + 4 个文本框 |
| 同图 `--no-ocr` | 1.1 s | 14 个 Freeform |
| **40 张批量（GPU 5 进程，默认）** | **11.2 s**（0.28 s/张） | 40 个 PPTX，全成功 |
| 40 张批量（CPU 6 进程） | 13.9 s | 同上 |
| 40 张批量（GPU 1 进程） | 26.5 s | 同上 |

单图各阶段（CPU 口径）：OCR 400ms / 写 PPTX 370ms / 对比图 50ms / vtracer 50ms / 去字 26ms。

### GPU 加速（DirectML）

| 图像尺寸 | CPU | DirectML | 加速 |
| --- | --- | --- | --- |
| 900×600 | 250 ms | 84 ms | **3.0x** |
| 1800×1200 | 561 ms | 235 ms | **2.4x** |

用的是 **onnxruntime-directml**（约 200MB）而不是 CUDA 版（约 3.5GB 依赖，实测下载一小时未完成）。
DirectML 走 DX12，任何现代显卡都能用，不需要装 CUDA/cuDNN。

```powershell
# 装 DirectML 版（自动替换 CPU 版）
uv pip uninstall onnxruntime
uv pip install --index-url https://mirrors.aliyun.com/pypi/simple/ onnxruntime-directml
```

开关：`FIG2PPT_USE_GPU=auto`（默认，自动检测）| `1`（强制）| `0`（强制 CPU）。

**注意**：LaMa 无法用 DirectML —— 它的 `rttn/MatMul` 节点 DML 未实现
（`MLOperatorAuthorImpl.cpp(2508)`），因此 LaMa 固定走 CPU，OCR 仍用 GPU。
两者独立，不影响日常使用（默认 `smart` 后端不需要 LaMa）。

## 边界

**能做到**：图形形状、位置、配色、线条、层级顺序；文字内容与坐标；PPTX + SVG。

**做不到**：

1. **文字语义** — 上下标、希腊字母、公式会认错。校对表就是为此设计。
2. **复合路径镂空** — 环形、中空箭头会被填实（python-pptx Freeform 不支持 even-odd 填充）。
3. **语义分组** — 一个箭头可能拆成多个子路径，视觉一致但编辑要多选。
4. **低分辨率** — 原图 <300 DPI 时 spline 拟合走形，建议先放大再转。

卡住时的升级路线：OCR 换 [surya](https://github.com/datalab-to/surya)（公式/版面更强）、去字换 [IOPaint](https://github.com/Sanster/IOPaint) 完整版、或只把最难的几张走付费接口。

## 文件

| 文件 | 用途 |
| --- | --- |
| `fig2ppt.py` | 主流水线（单文件/批量/校对/4 种去字后端） |
| `SKILL.md` | DSH skill 定义 |
| `compare.py` | 独立生成三格对比图 |
| `make_samples.py` | 生成演示样本 |
| `download_resumable.js` | 可续传分块下载器（LaMa 权重 / 任意大文件） |
| `download_lama.js` | 早期下载器（GitHub 源，已被上面替代） |
| `test_review.py` | 校对闭环回归测试 |
| `test_inpaint.py` | cv2 vs LaMa 对比 |
| `bench_inpaint.py` | 三后端客观评分（填充色一致性） |
| `check_fill.py` / `diagnose_smart.py` | 填充质量诊断 |
| `probe_preproc.py` / `probe_polarity.py` | ONNX 预处理/掩膜极性探测 |
| `show_inpaint.py` | 目视验收图（含 3 倍放大） |
| `samples/` | 演示输入 |
| `out-batch/` | 批量输出示例 |
| `cmp-cv2/` `cmp-smart/` `cmp-lama/` | 三后端各自的产物，便于对比 |

---

English: [README.en.md](README.en.md) · License: [MIT](LICENSE)

