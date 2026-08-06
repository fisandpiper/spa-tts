# Spanish TN → G2P → NeMo TTS

西班牙语 `es-419` 文本正则化、LLM G2P 与 NeMo TTS 的可复现实验工程。项目保留原有
260 条 TN 诊断集和 NeMo 合成链路，并补充内容寻址缓存、请求追踪、严重错误校验、IPA
误差指标和同声学模型 A/B 音频。

实际合成链路：

```text
原始文本
  → regex 类型提示
  → DeepSeek TN（raw → 校验 → 最多一次修复）
  → DeepSeek / eSpeak 两路 G2P
  → NeMo IPA token 校验与可审计兼容处理
  → NeMo FastPitch
  → HiFi-GAN
  → 同 speaker 的 A/B WAV
```

`eSpeak-NG` 既是独立对比基线，也作为 A/B 合成的基线 IPA 来源。两路使用相同 FastPitch、
HiFi-GAN 和 `speaker_id=5`，把实验变量限制在 G2P。

## Demo 页面

静态实验看板展示 TN/G2P 中间结果、基线对比、错误分析和可直接试听的 WAV：

- GitHub Pages：<https://fisandpiper.github.io/spa-tts/>
- 页面源码：`docs/index.html`
- Pages 工作流：`.github/workflows/pages.yml`

页面由 `main` 分支的 `docs/` 自动部署。仓库首次启用 Pages 时，需要在
**Settings → Pages → Build and deployment → Source** 中选择 **GitHub Actions**。

## 当前结果

| 模块 | 结果 |
|---|---:|
| TN 自建测试集 | 13 类 × 20 条，共 260 条 |
| DeepSeek TN 严格句准确率 | 225/260，86.54% |
| DeepSeek raw IPA 与 eSpeak 严格一致 | 188/200，94.00% |
| DeepSeek NeMo 输入 IPA 与 eSpeak 一致 | 192/200，96.00% |
| DeepSeek NeMo 输入 IPA 与 checkpoint 词典一致 | 188/195，96.41% |
| NeMo checkpoint 音素表合法率 | 200/200，100% |
| 复杂文本 TTS Demo | 6 组、12/12 A/B WAV 有效 |

这些是已有历史运行结果。当前 TN reference 是项目自建 canonical reference / pseudo-gold，
且数据参与过 prompt 调试，不是冻结盲测；86.54% 不能与其他 locale、数据划分或句级金标
结果直接比较。eSpeak 与 NeMo 词典是参考系统而非人工发音金标，因此 G2P 报告使用
“一致率（agreement）”而非“准确率（accuracy）”。兼容处理前后分别报告严格/宽松一致率
和 PER，每一项 IPA 改写也写入 CSV。

同模型标识、同 Prompt 的复现运行得到 223/260；发布结果按项目决策保留较优缓存运行
225/260。两者差异记录在 `outputs/tn_reproducibility_rerun_2026-08-06.json`，不得混成一次结果。

TN 输出同时保留 `deepseek_tn_raw` 与修复后的 `deepseek_tn`，以及各自的校验状态和 exact
match。校验器只拦截数字残留、单位/币种/URL 结构丢失等高置信严重错误，不证明语义完全正确。

## 目录

```text
work/
  run_deepseek_eval.py       # 统一 TN Prompt + NeMo-like G2P Prompt
  prepare_nemo_demos.py      # DeepSeek TN/G2P → NeMo IPA manifest
  analyze_g2p_nemo_like.py   # 200 词 eSpeak/NeMo 三方对比
  synthesize_nemo_demos.py   # FastPitch + HiFi-GAN 合成
  download_ngc_parallel.py   # 下载 NeMo checkpoint
  spanish_tn_g2p_dataset.json
  spanish_200_words.json
spa_tts/                    # 哈希、TN 校验、IPA/PER、manifest 契约
tests/                      # 离线单元测试
outputs/
  current_summary_metrics.json
  spanish_200_word_ipa_comparison_nemo_like.csv
  tn_deepseek_evaluation.csv
  spanish_tn_g2p_testset.xlsx
  nemo_demos_natural/        # 6 组、12 条 A/B WAV 与完整 manifest
```

## 环境准备

推荐 Python 3.12，并为 G2P 评测与 NeMo TTS 分开建立虚拟环境。

基础评测依赖：

```bash
python -m venv .venv-g2p
source .venv-g2p/bin/activate
pip install -r requirements.txt
```

NeMo 合成依赖：

```bash
python -m venv .venv-tts
source .venv-tts/bin/activate
pip install -r requirements-tts.txt
```

不同平台的 PyTorch/NeMo 可用组合可能不同；本次已验证环境记录在 `outputs/nemo_demos_natural/manifest.json`。

## API key

不要把 key 写入代码、JSON 或 shell 脚本。运行时通过环境变量传入：

```bash
export LLM_BASE_URL="https://api.deepseek.com"
export LLM_MODEL="deepseek-v4-flash"
export LLM_API_KEY="your-key-here"
```

`DEEPSEEK_API_KEY` 仍作为兼容别名。若两者都未设置，脚本会使用隐藏输入提示。key 不会写入
结果文件。API 缓存键由模型、完整 prompt、参数和 payload 的 SHA-256 生成，改变输入不会错误
复用旧批次；运行产物记录模型 ID、哈希、原始响应、延迟、token 和缓存状态。

## 运行评测

生成 TN 和 200 高频词 IPA：

```bash
python work/run_deepseek_eval.py
```

与 eSpeak 和 NeMo checkpoint 内置词典对比：

```bash
python work/analyze_g2p_nemo_like.py
```

其中分析脚本需要以下 checkpoint 存在：

```text
work/models/tts_es_fastpitch_multispeaker.nemo
```

## 运行端到端 Demo

下载 checkpoint：

```bash
python work/download_ngc_parallel.py \
  tts_es_fastpitch_multispeaker.nemo \
  work/models/tts_es_fastpitch_multispeaker.nemo

python work/download_ngc_parallel.py \
  tts_es_hifigan_ft_fastpitch_multispeaker.nemo \
  work/models/tts_es_hifigan_ft_fastpitch_multispeaker.nemo
```

生成 DeepSeek TN/G2P 与 eSpeak 基线的 A/B manifest：

```bash
python work/prepare_nemo_demos.py
```

合成音频：

```bash
python work/synthesize_nemo_demos.py
```

输出位于 `outputs/nemo_demos_natural/`。每条 demo 生成 `_llm.wav` 和 `_espeak.wav`，共
6 组、12 个 WAV；旧的单路历史 WAV 保留，不会被覆盖。

## 自动检查

```bash
pip install -r requirements-dev.txt
python -m ruff check spa_tts tests work/run_deepseek_eval.py work/analyze_g2p_nemo_like.py work/prepare_nemo_demos.py work/synthesize_nemo_demos.py
python -m pytest -q
```

## 安全与仓库体积

以下内容不会进入 Git：

- `DEEPSEEK_API_KEY`、`.env` 等凭据；
- DeepSeek 调用缓存；
- Python 虚拟环境；
- NeMo `.nemo` 模型权重；
- Python 缓存与本地临时文件。

仓库保留评测数据、指标、报告及 6 组共 12 条可直接试听的 A/B WAV。
