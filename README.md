# Spanish TN → G2P → NeMo TTS

西班牙语 `es-419` 文本正则化、LLM G2P 与 NeMo TTS 的开发版实验工程。

实际合成链路：

```text
原始文本
  → regex 类型提示
  → DeepSeek TN
  → DeepSeek NeMo-like G2P
  → NeMo IPA token 校验与确定性兼容处理
  → NeMo FastPitch
  → HiFi-GAN
  → WAV
```

`eSpeak-NG` 仅用于离线对比，不参与实际 TTS 合成。

## Demo 页面

静态实验看板包含完整 TN/G2P 链路、严格与语义等价指标、错误归因以及 6 条可直接试听的 WAV：

- GitHub Pages：<https://fisandpiper.github.io/spa-tts/>
- 页面源码：`docs/index.html`
- Pages 工作流：`.github/workflows/pages.yml`

页面由 `main` 分支的 `docs/` 自动部署。如果仓库第一次使用 GitHub Pages，需要在 **Settings → Pages → Build and deployment → Source** 中选择 **GitHub Actions**。

## 当前结果

| 模块 | 结果 |
|---|---:|
| TN 自建测试集 | 13 类 × 20 条，共 260 条 |
| DeepSeek TN 严格句准确率 | 225/260，86.54% |
| DeepSeek raw IPA vs eSpeak | 188/200，94.00% |
| DeepSeek NeMo 输入 IPA vs eSpeak | 192/200，96.00% |
| DeepSeek NeMo 输入 IPA vs checkpoint 词典 | 188/195，96.41% |
| NeMo checkpoint 音素表合法率 | 200/200，100% |
| 复杂文本 TTS Demo | 6/6 WAV 有效 |

注意：当前 TN reference 是项目自建 canonical reference / pseudo-gold，尚未经过西班牙语母语专家复核。eSpeak 与 NeMo 词典也是对比基线，不是人工发音金标。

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
outputs/
  current_summary_metrics.json
  spanish_200_word_ipa_comparison_nemo_like.csv
  tn_deepseek_evaluation.csv
  spanish_tn_g2p_testset.xlsx
  nemo_demos_natural/        # 6 条 WAV 与完整 manifest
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
export DEEPSEEK_API_KEY="your-key-here"
```

如果没有设置环境变量，脚本会使用隐藏输入提示读取 key。key 不会写入结果文件；API 响应缓存默认写入 `work/deepseek_cache.json`，该文件已被 `.gitignore` 排除。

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

生成 DeepSeek TN/G2P manifest：

```bash
python work/prepare_nemo_demos.py
```

合成音频：

```bash
python work/synthesize_nemo_demos.py
```

输出位于 `outputs/nemo_demos_natural/`。

## 安全与仓库体积

以下内容不会进入 Git：

- `DEEPSEEK_API_KEY`、`.env` 等凭据；
- DeepSeek 调用缓存；
- Python 虚拟环境；
- NeMo `.nemo` 模型权重；
- Python 缓存与本地临时文件。

仓库保留体积较小的评测数据、指标、报告及 6 条可直接试听的 WAV。
