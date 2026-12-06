---
name: fig2ppt
description: "科研图/位图 → 可编辑 PPTX/SVG 的免费本地流水线。vtracer 矢量化 + RapidOCR 离线去字 + python-pptx 原生 Freeform 写入，全程离线零费用，替代 cell_su7 等按张收费的云端路径识别（约 1 元/张）。支持单文件/批量/OCR 校对回填/LaMa 高质量去字。Triggers: 图片转PPT, 图片转可编辑, 位图转矢量, 科研图重建, 图片转PPTX, 图片转SVG, 去字, 去文字, fig to ppt, image to editable pptx, raster to vector, 把这张图变成可编辑的, 批量转PPT, 图转矢量."
---

# fig2ppt — 图片转可编辑 PPTX（免费本地）

## 何时用这个 skill

用户要把**一张图片变成可编辑的 PPT / 矢量文件**，典型场景：

- 截图/位图的科研图、流程图、通路图、统计图 → 要能改字改色改形状
- 论文插图被人发成 PNG，需要重新做成 PPT 汇报
- 要 SVG 拿去 Illustrator / Inkscape 继续编辑

**不适用**：照片、复杂插画、手写体、需要语义级重建的场合（这些免费方案撑不住，见「边界」）。

## 核心事实：这条链为什么免费

市面上有同类工具（如 `cell_su7`）按张收费约 1 元，收的是**云端路径识别 API**。它的客户端代码本身是 MIT 开源的。本 skill 用三个开源件替换那个付费环节：

| 付费环节 | 免费替代 | 许可 |
| --- | --- | --- |
| 云端路径识别 | **vtracer** 本地位图转矢量 | MIT |
| 云端去字模型 | **RapidOCR**（ONNX 离线）+ inpaint | Apache-2.0 |
| 服务端生成 PPTX | **python-pptx** 原生 Freeform | MIT |

**全程离线**：图片不上传，涉密/未发表数据安全；无限次，0 元。

## 环境

脚本与虚拟环境在本项目目录（下文用 `<PROJECT>` 表示）

```powershell
cd <PROJECT>
.\.venv\Scripts\python.exe .\fig2ppt.py --help
```

首次在新机器部署：

```powershell
uv venv .venv --python 3.12
uv pip install --python .\.venv\Scripts\python.exe `
  vtracer rapidocr-onnxruntime opencv-python-headless python-pptx `
  svgpathtools pillow numpy pymupdf
```

**LaMa 是可选的**，只有 `--inpaint lama` 才需要。默认的 `smart` 后端零额外依赖。

```powershell
# 可选：LaMa ONNX（208MB，用可续传下载器从 HF 镜像拉）
uv pip install --python .\.venv\Scripts\python.exe onnxruntime
node .\download_resumable.js "https://hf-mirror.com/Carve/LaMa-ONNX/resolve/main/lama_fp32.onnx" .\.models\lama_fp32.onnx 8 4
```

## 命令

### 单文件

```powershell
.\.venv\Scripts\python.exe .\fig2ppt.py 输入.png -o 输出.pptx
```

产物（与输入同目录或 `-o` 指定目录）：

| 文件 | 内容 |
| --- | --- |
| `<名>.pptx` | 原生可编辑：每个图形是 Freeform，每个文字是独立文本框 |
| `<名>.svg` | 矢量中间件，可直接丢进 Illustrator / Inkscape |
| `<名>_cleaned.png` | 去字后的图（核对用） |
| `<名>_compare.png` | 原图 / 去字 / 矢量化 三格对比图 |
| `<名>_text-manifest.json` | 每段文字的 bbox、置信度、原始 OCR 结果 |

### 批量（默认并发）

```powershell
.\.venv\Scripts\python.exe .\fig2ppt.py --batch .\图片文件夹 -o .\输出文件夹 --colors 24
```

默认 5 进程（有 GPU 时 OCR 走 DirectML），40 张图约 11 秒（纯 CPU 6 进程约 14 秒）。
手动调：`--jobs 4 --ort-threads 4`。

自动生成 `batch-report.md`（含汇总、需校对清单、明细表）与 `batch-report.csv`。
加 `--recursive` 递归子目录，`--force` 重跑已有产物。

### OCR 校对（文字准了才算真完成）

```powershell
# 1) 导出校对表
.\.venv\Scripts\python.exe .\fig2ppt.py 输入.png --review-dump

# 2) 打开 <名>_review.csv，在 text_yours 列填正确文字（空着表示用自动结果）
#    ocr_raw  = 原始识别
#    text_auto = 自动修正后
#    text_yours = 你填的，优先级最高

# 3) 回填并重新生成
.\.venv\Scripts\python.exe .\fig2ppt.py 输入.png -o 输出.pptx --apply-review .\<名>_review.csv
```

CSV 用 `utf-8-sig` 编码，WPS / Excel 直接双击打开不乱码。

### 调参

| 选项 | 默认 | 说明 |
| --- | --- | --- |
| `--colors N` | 32 | 量化色数。配色复杂 → 48~64；纯线条图 → 8~16 |
| `--speckle N` | 4 | 噪点过滤像素。图有扫描噪点 → 8；要细致 → 1~2 |
| `--inpaint` | auto | `auto`/`smart` = 背景色精确填充 + 线条接回（**默认，最准**）；`cv2` 快但纯色区会糊；`lama` 纹理背景用 |
| `--no-ocr` | 关 | 图里没文字时用，快一倍 |
| `--svg-only` | 关 | 只要 SVG（给 Illustrator 用） |
| `--max-dim N` | 4000 | 超过此尺寸先等比缩小，防爆内存 |

**去字后端实测（13 段文字 × 3 图，判据=填充色与背景的一致性）**：

| 后端 | 填充一致 | 平均色差 |
| --- | --- | --- |
| `smart`（默认） | **13/13** | **0.0** |
| `cv2` | 12/13 | 3.8 |
| `lama` | 11/13 | 9.2 |

所以：**默认就用 smart，别急着配 LaMa**。只有照片/渐变纹理背景才值得 `--inpaint lama`（需先下 208MB ONNX 权重）。

## 推荐参数组合

| 图的类型 | 参数 |
| --- | --- |
| 流程图 / 方框箭头 | 默认（smart 自动填背景色并接回线条） |
| 统计图（多色块） | `--colors 48 --speckle 1` |
| 带文字的通路图 | 默认 + 校对（`--review-dump`） |
| 扫描件 / 有噪点 | `--colors 32 --speckle 8` |
| 照片 / 渐变纹理 | `--inpaint lama` |

## 工作流程（照这个顺序做）

1. **确认输入**：读图，判断是矢量风（线条/色块清晰）还是照片风。照片风直接告诉用户此路不通。
2. **跑一遍**：`fig2ppt.py 输入 -o 输出.pptx`，看对比图 `*_compare.png`。
3. **验收**：对比图三格——原图 vs 去字 vs 矢量化。检查图形位置、配色、连线是否一致。
4. **看报告**：若打印了「N 段低置信需校对」，走校对流程。
5. **校对回填**：`--review-dump` → 改 CSV → `--apply-review`。
6. **交付**：给用户 PPTX + 对比图 + 校对表，并说明还需人工确认的地方。

## 边界（必须如实告知用户）

能做到：图形形状、位置、配色、线条、层级顺序；文字内容与坐标；PPTX + SVG 双格式。

做不到：

1. **文字语义** — OCR 会把上下标、希腊字母、公式认错。校对表就是为此存在。
2. **复合路径镂空** — 带孔洞的图形（环形、中空箭头、文字轮廓）会被填实。python-pptx 的 Freeform 不支持 even-odd 填充规则。
3. **语义分组** — 原图一个箭头可能被拆成 3 个子路径。视觉一致，但编辑时要多选。
4. **低分辨率** — 原图 < 300 DPI 时 spline 拟合会走形。

如果这些边界确实卡住用户（例如大量公式的机制图），升级路线：

- OCR 换 **surya**（版面分析 + 公式识别更强）
- 去字换 **IOPaint** / **LaMa** 完整版
- 只把最难的那几张走付费接口，而非整套订阅

## 排错

| 现象 | 原因 / 处理 |
| --- | --- |
| `PermissionError: .cache\torch` | 脚本已自动把 TORCH_HOME 指向项目内 `.cache`；仍失败则删该目录重建 |
| LaMa 卡在 0% 下载 | `torch.hub` 单线程会卡死。改用 ONNX 路线（见上），或 `node download_resumable.js` 手动下 |
| `--inpaint lama` 报错回退 smart | ONNX 权重没下完或不在 `.models\lama_fp32.onnx`（约 208MB） |
| 跑起来没走 LaMa | 默认就是 `smart`，不是 LaMa。要看是否用 LaMa 看输出里「去字后端」字段 |
| 下载器报「目标文件比预期大」 | 之前用追加模式写出过错位文件，脚本已自动删除，重跑即可 |
| 大文件下载慢/断 | `node download_resumable.js <url> <dest>` 支持断点续传，中断后重跑只补缺块 |
| `libcairo` 找不到 | 不要装 cairosvg。渲染对比图用 PyMuPDF（脚本已内置） |
| 图形全黑 / 填充丢失 | SVG 的 `fill` 不是十六进制。检查 `parse_color` 是否覆盖到该写法 |
| PPTX 打开很慢 | 矢量对象过多。降 `--colors`、加 `--speckle` |
| 中文乱码 | PowerShell 里设 `$env:PYTHONIOENCODING='utf-8'` |

## 参考

- 项目目录 README：`<PROJECT>/README.md`
- vtracer: https://github.com/visioncortex/vtracer
- RapidOCR: https://github.com/RapidAI/RapidOCR
- 被替代的收费项目（MIT 客户端 + 付费 API）：https://github.com/yrui-cmd/cell_su7

