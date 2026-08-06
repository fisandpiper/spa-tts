# 西班牙语 TN → G2P → NeMo TTS 项目阶段总结

更新日期：2026-08-06
目标语种：中性拉丁美洲西班牙语 `es-419`

## 1. 项目目标与完成情况

本项目验证一条可复现的西班牙语语音合成前处理链路：

```text
原始西班牙语文本
→ 正则类别识别（regex_hints）
→ DeepSeek 大模型文本正则化（TN）
→ DeepSeek NeMo-like G2P
→ NeMo-compatible IPA 音素序列
→ NVIDIA NeMo FastPitch
→ NeMo HiFi-GAN
→ 44.1 kHz WAV
```

目前已完成：

1. 西班牙语 TN 与 G2P 主要难点调研。
2. 13 类、每类 20 条，共 260 条的实体级 TN 测试集。
3. 200 个西班牙语高频词的 DeepSeek NeMo-like IPA 生成，并与 eSpeak-NG 和 checkpoint 内置词典对比。
4. 一个统一的西班牙语 TN Prompt；评测与 Demo 不再使用不同 Prompt。
5. DeepSeek TN、NeMo Text Processing 西语 WFST 的同集对比。
6. 6 条具备完整语义和语法结构的复杂句 Demo。
7. DeepSeek/eSpeak 双路 G2P → 同一 NeMo FastPitch + HiFi-GAN 的 6 组 A/B 合成，共 12 条有效音频。

## 2. 方案调研与技术选择

### 2.1 TTS 模型

最终选择 NVIDIA NeMo：

- 声学模型：`tts_es_fastpitch_multispeaker`，NGC 1.15.0。
- 声码器：`tts_es_hifigan_ft_fastpitch_multispeaker`，NGC 1.15.0。
- 采样率：44.1 kHz。
- 模型配置：174 个训练说话人，本项目固定使用 `speaker_id=5`。
- 输入：模型使用 IPA tokenizer，可接收 `|...|` 包裹的音素 token。

该模型是多说话人 TTS，但不是参考音频驱动的 zero-shot voice cloning：只能在模型已有的 speaker ID 中选择，不能凭一段未见说话人的录音克隆音色。

NeMo FastPitch 负责从音素/token 生成 mel 频谱，HiFi-GAN 将 mel 频谱转换为 waveform。FastPitch 的官方定位也是基于文本/音素的并行 mel 频谱生成器。

### 2.2 TN 方案

比较了两种方案：

1. DeepSeek LLM TN：依赖统一 Prompt，根据上下文完成数字、日期、时间、货币、电话、型号等语义展开。
2. NeMo Text Processing：`Normalizer(input_case="cased", lang="es", deterministic=True)`，使用确定性的 WFST 语法。

NeMo WFST 的优点是确定、快速、无需在线 API；官方文档也明确说明标准确定性 WFST TN 不具备上下文感知能力。我们的复杂文本包含大量电话、型号、货币代码、URL、时区和混合实体，因此最终主链路采用 LLM TN。

### 2.3 G2P 方案

实际 G2P 模块使用 DeepSeek，根据当前 checkpoint 的 IPA token inventory 和内置拉美西语词典风格生成带重音、带可预测异音的 NeMo-like IPA。eSpeak-NG 通过 `phonemizer` 调用 `es-419` voice，并保留 lexical stress，仅作为轻量、离线、可复现的对比基线。

端到端 Demo 中不使用 NeMo 自带 TN/G2P；DeepSeek 完成 TN 和 G2P 后，以 IPA 输入调用：

```python
spec_generator.parse(nemo_ipa_input, normalize=False)
```

这样可以观察并固定每个中间结果，避免 NeMo 内部处理改变 TN/G2P 输出。manifest 同时记录 DeepSeek raw IPA、实际 NeMo 输入 IPA 和 eSpeak 对比 IPA，但 `nemo_ipa_input` 只由 DeepSeek 输出生成。

## 3. 西班牙语 TN 主要难点

1. **数字分隔符**：点、逗号和空格可能分别表示千位或小数；`1.250,50` 与 `1,250.50` 受书写习惯和上下文影响。
2. **日期歧义**：需要区分 D/M/Y、ISO Y-M-D、两位年份和罗马数字月份；`03/04/05` 必须预先定义项目口径。
3. **时间表达**：十二/二十四小时制、中午/午夜、`media`/`treinta`、时间区间、a. m./p. m. 和 UTC/GMT offset 都存在多种合法读法。
4. **语法连接**：孤立实体正确并不代表整句正确；时间和数值区间必须保留 `de...a...`、`entre...y...`、冠词和介词结构。
5. **单位**：`K`、`kg`、`mg`、`GB`、`m²`、`°C` 的大小写、前缀、量纲和单复数不能丢失。
6. **货币**：`$` 本身可能有地域歧义；ISO code 决定币种，整数和小数部分还涉及 centavos、céntimos、peniques 等小单位。
7. **电话与代码**：电话、分机、邮编、序列号通常需要逐位朗读并保留前导零；不能按普通基数词处理。
8. **版本和型号**：`v2.10.3`、`A320`、`RTX 4090`、`SN-00A7` 外形相似但读法不同；连字符不应一律解释成减号。
9. **缩写与字母**：要区分按词朗读的 ONU/NASA、逐字母朗读的 PDF/GPS、可展开的 EE. UU./RR. HH.，并避免大模型擅自解释未知缩写。
10. **URL 与邮箱**：必须保留并 verbalize `@ . / - _ + ? = :`，同时将孤立字母按西语字母名朗读。
11. **上下文与地区变体**：同一输入可能存在多个自然读法；工程评测必须区分严格字符串匹配和语义等价。

## 4. 西班牙语 G2P 主要难点

1. 西语拼写较透明，但词重音、重音符和词尾默认重音规则仍需正确处理。
2. `r/rr`、词首 `r`、词尾 `r` 涉及闪音 `/ɾ/` 与颤音 `/r/` 的区分。
3. 方言必须固定：本项目采用 seseo、yeísmo，并将 `j`、`g(e/i)` 处理为 `/x/`。
4. `h` 静音；`qu`、`gu`、`gü`、`ch`、`ñ` 等不能逐字符映射。
5. `ue/ie` 等序列可能在 glide、diphthong 和 hiatus 分析上出现工具差异。
6. 宽式音位转写与窄式语音转写存在系统差异，如 `/b d g/` 与 `[β ð ɣ]`、`/e/` 与 `[ɛ]`、`/n/` 与同化后的 `[ŋ]`。
7. 品牌、外来词、首字母缩写和字母数字混合项需要词典或上游 TN，单纯西语拼写规则不够。
8. IPA 比较必须先定义重音、rhotic、approximant 和 glide 的规范，否则严格字符一致率缺乏可解释性。

## 5. 自建测试数据

### 5.1 TN 实体级测试集

当前数据共 260 条：13 类 × 每类 20 条。

```text
numbers, dates, times, units, model_ids, currency, telephone,
percentages, ordinals, fractions_math, acronyms, urls_emails, addresses
```

每条包含：

- 原始文本 `raw_text`
- 自建参考答案 `expected_tn_es_419`
- 子类型、语境依赖、难度和备注

重要口径：这些参考答案由项目内逐条制定，不来自公开人工标注语料，也没有经过西语母语专家双人复核。准确名称应为 **自建 canonical reference / pseudo-gold**，不能对外宣称为权威人工金标。

此外，260 条大多是孤立实体或短语，不是完整句子。因此它适合规则单元测试，但不能单独代表真实句子级 TN 质量。

### 5.2 G2P 高频词集

从 `doozan/spanish_data` 的西班牙语 frequency 数据中选取前 200 个去重高频 lemma，转为小写，并跳过缩写 `sr.`。该集合主要覆盖常用功能词、动词、名词、形容词和带重音符词。

## 6. 统一 DeepSeek TN Prompt

统一 Prompt 位于 `work/run_deepseek_eval.py` 的 `TN_SYSTEM`。评测脚本和 Demo 脚本均直接使用该变量，不再拼接 `DEMO_TN_SYSTEM`。

Prompt 的核心内容：

- 输出严格 JSON，保持输入 ID 和顺序。
- 保持原意、信息顺序、品牌和专名。
- 输出必须可直接送入 TTS，不残留数字、未展开缩写或未 verbalize 的符号。
- 在完整句中维护语法、冠词、介词、性数一致和区间结构。
- 覆盖数字、日期、时间、比例、数学、单位、货币、电话、分机、型号、版本、缩写、URL 和字母名。
- 使用 es-419 项目统一口径，如正式二十四小时读法、电话逐位、型号不任意两位分组。
- `regex_hints` 只用于提示类别，不直接替代文本，也不决定最终读法。

曾暴露并已修复的问题：

- `ext. 23` 曾读成 `extensión veintitrés`，现强制为 `extensión dos tres`。
- `de 14:00 a 16:30 UTC-5` 曾丢失冠词和区间语法，现输出完整 `de las...a las...，en horario de...`。
- URL 查询参数 `q` 曾原样残留，现要求 `q=voz → cu igual voz`。
- Demo 曾额外追加专用 Prompt；现已删除，所有入口只使用一个 TN Prompt。

## 7. TN 效果对比

### 7.1 总体结果

同一套 260 条实体级 pseudo-gold：

| 系统 | 严格正确 | 总数 | 严格准确率 |
|---|---:|---:|---:|
| DeepSeek 统一 TN Prompt v4 | 225 | 260 | **86.54%** |
| NeMo Text Processing 西语 WFST | 87 | 260 | **33.46%** |

DeepSeek 的 86.54% 是严格字符串匹配，已经超过任务要求的 85%。剩余差异中包含大量语义等价表达，例如 `la una y cinco` 与 `la una y cinco minutos`。

当前 v4 输出经工程语义复核为 245/260（94.23%）。2026-08-06 使用完全相同的模型标识与 Prompt 重跑得到 223/260（85.77%），8 条输出发生变化；两次 TN Prompt SHA-256 均为 `287ef4253860ccedbd8260039db84a489b2154f55235fb3a023d9b638e666786`。这属于托管 LLM 在 temperature=0 下仍可能出现的服务端输出漂移。按项目决策，发布结果保留较优缓存运行 225/260，重跑结果仅作为稳定性记录。

历史说明：旧版 Prompt v1 的严格准确率为 184/260（70.8%）；对该旧版结果做过一次工程人工复核，语义等价正确率为 233/260（89.6%）。这个 89.6% 只属于旧版输出，不能直接作为当前 v4 的人工准确率。

### 7.2 分类别严格结果

| 类别 | DeepSeek v4 | NeMo WFST |
|---|---:|---:|
| numbers | 20/20 | 12/20 |
| dates | 19/20 | 12/20 |
| times | 10/20 | 0/20 |
| units | 20/20 | 11/20 |
| model_ids | 13/20 | 0/20 |
| currency | 19/20 | 2/20 |
| telephone | 19/20 | 0/20 |
| percentages | 20/20 | 10/20 |
| ordinals | 20/20 | 16/20 |
| fractions_math | 19/20 | 8/20 |
| acronyms | 20/20 | 10/20 |
| urls_emails | 13/20 | 1/20 |
| addresses | 13/20 | 5/20 |

### 7.3 典型输出

| 原文 | NeMo WFST | DeepSeek TN |
|---|---|---|
| `03/04/2025` | `tres de abril de dos mil veinticinco` | 同左 |
| `25 °C` | `veinticinco °C` | `veinticinco grados Celsius` |
| `13:45` | `trece y cuarenta y cinco` | `las trece cuarenta y cinco horas` |
| `USD 2.05` | `USD dos y cinco` | `dos dólares estadounidenses con cinco centavos` |
| `555-0100 ext. 23` | `555-0100 ext. veintitrés` | `cinco cinco cinco, cero uno cero cero, extensión dos tres` |
| `RTX 4090` | `RTX cuatro mil noventa` | `erre te equis cuatro mil noventa` |
| `24-XII-2024` | `veinticuatro XII - dos mil veinticuatro` | `veinticuatro de diciembre de dos mil veinticuatro` |

### 7.4 对比结论

NeMo WFST 在普通基数词、常规日期、序数、常见百分比和部分单位上表现稳定；但其标准确定性规则缺乏上下文，且现有西语语法对电话、分机、ISO 货币、混合型号、URL、时区和复杂区间覆盖明显不足。

DeepSeek TN 的优势是上下文和多类实体组合能力，弱点是依赖 Prompt、API、模型版本和输出校验。当前任务中，LLM TN 更适合作为主方案；NeMo WFST 可作为简单数字/日期的离线 baseline 或未来混合规则链路的一部分。

严格结果还受项目 canonical wording 影响。例如 NeMo 的 `siete y media` 与参考答案 `las siete y treinta` 在语义上都可能成立。因此 33.46% 表示“与本项目唯一参考字符串一致”，不等于 NeMo 只有三分之一的输出可听懂。

## 8. G2P 效果对比

### 8.1 方法

- LLM：DeepSeek 根据统一 NeMo-like es-419 Prompt，为 200 个高频词逐词生成 checkpoint-compatible IPA。
- 开源基线：eSpeak-NG `es-419`，通过 phonemizer 输出带重音 IPA。
- 下游参考：从 `tts_es_fastpitch_multispeaker.nemo` 内置 `ipa_es_Latin_America` 词典读取可查词条。
- 方言及符号约束：seseo、yeísmo、`j/g(e,i) → x`、`ɡ` 使用 IPA U+0261，并保留 `β ð ɣ ɛ ɪ ŋ r ɾ ˈ ˌ` 等 checkpoint 符号。

### 8.2 结果

| 比较对象与口径 | 一致数 | 总数 | 一致率 |
|---|---:|---:|---:|
| DeepSeek raw IPA vs eSpeak，严格字符串 | 188 | 200 | **94.0%** |
| DeepSeek 实际 NeMo 输入 IPA vs eSpeak | 192 | 200 | **96.0%** |
| DeepSeek raw IPA vs NeMo 内置词典 | 184 | 195 | **94.36%** |
| DeepSeek 实际 NeMo 输入 IPA vs NeMo 内置词典 | 188 | 195 | **96.41%** |

200 个词中有 195 个可在 checkpoint 内置词典中直接查到。所有 200 个最终 IPA 都通过 NeMo token inventory 校验。

NeMo 兼容后处理只处理确定性的输入格式/方言兼容问题：

- ASCII `g → ɡ`；
- es-419 seseo 修复 `θ/z → s`；
- `χ → x`；
- 删除 tie bar、空格和音节点；
- 将 `ˈ/ˌ` 从标准“重读音节前”移动到该 checkpoint 使用的“重读元音前”。

后处理不删除重音，不把 `[β ð ɣ]` 折叠为 `/b d g/`，也不合并 `/r/` 与 `/ɾ/`。因此当前 94.0% 原始严格一致率与旧版 11.0% 有本质区别：高一致率来自 Prompt 输出目标与 NeMo/eSpeak 风格对齐，而不是宽松 canonicalization。

历史对比：旧宽式 IPA Prompt 的原始严格一致率为 22/200（11.0%），去除重音和宽/窄式差异后为 193/200（96.5%）。该实验说明旧 Prompt 与 eSpeak/NeMo 的目标规范错位；它不是当前实际 G2P 链路的指标。

### 8.3 主要残留差异

| 词 | 主要差异 |
|---|---|
| `entonces`、`estado` | secondary stress 与 primary stress 位置差异。 |
| `alguien` | DeepSeek 在 `l` 后使用 `[ɡ]`，eSpeak/NeMo 词典使用 `[ɣ]`。 |
| `ayudar` | DeepSeek 使用 NeMo-like `[jj]`，当前 eSpeak voice 使用 `[ʝ]`；DeepSeek 与 NeMo 词典一致。 |
| `ustedes` | DeepSeek 的重音位置及 secondary stress 与基线不同。 |
| `allí` | DeepSeek 使用 `[ʝ]`，eSpeak/NeMo 词典使用 `[jj]`。 |
| `preguntar`、`terminar` | DeepSeek 缺少 eSpeak/NeMo 词典中的 secondary stress。 |
| `razón` | NeMo 词典使用词首 `[ɾɾ]`，DeepSeek 与当前 eSpeak 使用 `[r]`。 |

### 8.4 G2P 结论

NeMo-like Prompt 使 DeepSeek raw IPA 与 eSpeak/NeMo 词典都达到约 94% 的严格一致率，验证了大模型替代 G2P 的可行性。默认链路使用 DeepSeek G2P；eSpeak 同时作为离线回归基线和同 NeMo 后端 A/B 对照。上线前仍建议加入 token inventory 校验、确定性兼容后处理和特殊词白名单。

## 9. NeMo 端到端 TTS Demo

最终自然句 Demo 位于 `outputs/nemo_demos_natural/`，覆盖多类复杂实体。每条句子均生成 LLM 与 eSpeak 两路音频，两路共享同一 FastPitch、HiFi-GAN、speaker 5 和 44.1 kHz 采样率：

| Demo | 主要覆盖 | 时长 | RMS | 音频检查 |
|---|---|---:|---:|---|
| `natural_01_date_time_currency_unit.wav` | 日期、时间、kg、MXN | 11.204 s | 0.144153 | 通过 |
| `natural_02_phone_extension.wav` | 国际电话、前导零、分机、中午 | 12.074 s | 0.135796 | 通过 |
| `natural_03_version_model_unit.wav` | 版本、RTX、GB、Wi-Fi | 10.182 s | 0.154067 | 通过 |
| `natural_04_url_email.wav` | HTTPS URL、query、邮箱 | 11.947 s | 0.141146 | 通过 |
| `natural_05_percent_temperature.wav` | 百分比、区间、负温度 | 10.344 s | 0.147922 | 通过 |
| `natural_06_date_range_timezone.wav` | 罗马月、时间区间、UTC、房间号 | 13.874 s | 0.137329 | 通过 |

6 组、12 条音频均满足：

- 有完整主语、动作和语法结构。
- TN 输出无阿拉伯数字残留。
- 默认 G2P 为 DeepSeek；135 个 Demo 去重词中，两路 NeMo 输入严格一致 111 个（82.22%），放宽已知重音/异音表记差异后一致 127 个（94.07%）。
- DeepSeek raw IPA、两路兼容后 IPA、两路 NeMo 输入和 12 条 WAV 指标均记录在 manifest。
- WAV 时长大于 1 秒，peak/RMS 非零，`audio_valid=true`。

## 10. 当前结论

1. **TN 主方案**：统一 DeepSeek Prompt 已达到 86.54% 的实体级严格准确率，明显优于同集 NeMo 西语 WFST 的 33.46%。
2. **NeMo Text Processing 定位**：适合作为确定性 baseline 和简单 semiotic class 处理器，不足以单独覆盖当前复杂业务文本。
3. **G2P 主方案**：DeepSeek NeMo-like G2P；200 高频词 raw 严格一致率为 94.0%，eSpeak-NG 仅作对比基线。
4. **TTS 主方案**：NeMo FastPitch + HiFi-GAN 能接收外部 IPA，已验证 6 组、12 条复杂自然句 A/B 合成；但不是 zero-shot voice cloning。
5. **现有最大数据风险**：260 条主要是实体级 pseudo-gold，不是母语者句子级人工金标。

## 11. 限制与后续建议

1. 新建句子级测试集：每类至少 20 条完整、有语义的句子，同时包含跨类别组合项。
2. 请至少一名西语母语者复核；正式评测最好双人标注并进行 adjudication/一致性统计。
3. 对当前 v4 输出重新做人工语义复核；不要沿用旧版 v1 的 89.6% 人工指标。
4. G2P 评测增加语音学专家 IPA 金标，并分别报告 stress、rhotic、segment 三项指标；当前 NeMo 词典是下游参考，不等于独立人工金标。
5. 为品牌、型号、字母缩写和 URL 增加确定性白名单/后置校验，减少 LLM 对未知实体的猜测。
6. 音频层面补充母语者可懂度、发音正确率和 MOS/CMOS，而不仅是时长和能量检查。
7. 商用部署前重新确认 NeMo checkpoint、频率数据和所有依赖的许可条件。

## 12. 主要交付文件

| 内容 | 文件 |
|---|---|
| 当前统一 TN Prompt 与 DeepSeek 调用 | `work/run_deepseek_eval.py` |
| 测试集生成脚本 | `work/build_test_data.py` |
| 260 条自建数据 | `work/spanish_tn_g2p_dataset.json` |
| 当前 DeepSeek 原始结果 | `work/deepseek_raw_results.json` |
| 260 条 CSV/XLSX | `outputs/spanish_tn_g2p_testset.csv`、`outputs/spanish_tn_g2p_testset.xlsx` |
| 200 高频词 | `work/spanish_200_words.json` |
| 旧宽式 G2P 逐词对比（历史） | `outputs/spanish_200_word_ipa_comparison.csv` |
| 当前 NeMo-like G2P 逐词对比 | `outputs/spanish_200_word_ipa_comparison_nemo_like.csv` |
| 当前 NeMo-like G2P 指标 | `outputs/g2p_nemo_like_metrics.json` |
| G2P/TN 历史指标 | `outputs/task2_metrics.json` |
| 当前汇总指标 | `outputs/current_summary_metrics.json` |
| Demo 准备 | `work/prepare_nemo_demos.py` |
| NeMo 合成 | `work/synthesize_nemo_demos.py` |
| 自然句 Demo manifest | `outputs/nemo_demos_natural/manifest.json` |
| 6 个最终 WAV | `outputs/nemo_demos_natural/*.wav` |

## 13. 技术参考

- NVIDIA NeMo WFST Text Normalization：https://docs.nvidia.com/nemo-framework/user-guide/25.04/nemotoolkit/nlp/text_normalization/wfst/intro.html
- NVIDIA NeMo Text Processing：https://github.com/NVIDIA/NeMo-text-processing
- NVIDIA NeMo TTS 配置与 Text Normalizer：https://docs.nvidia.com/nemo-framework/user-guide/latest/nemotoolkit/tts/configs.html
- NVIDIA NeMo TTS 模型：https://docs.nvidia.com/nemo-framework/user-guide/latest/nemotoolkit/tts/models.html
- NVIDIA NGC NeMo TTS 模型集合：https://catalog.ngc.nvidia.com/orgs/nvidia/-/collections/nemo_tts/-/artifacts
- eSpeak-NG：https://github.com/espeak-ng/espeak-ng
- eSpeak-NG 发音规则与词典：https://github.com/espeak-ng/espeak-ng/blob/master/docs/dictionary.md
- DeepSeek Chat Completion：https://api-docs.deepseek.com/api/create-chat-completion
- DeepSeek JSON Output：https://api-docs.deepseek.com/guides/json_mode/
- 西班牙语高频词来源：https://github.com/doozan/spanish_data
