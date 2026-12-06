# hibikase

面向嗓音女性化练习的**纯本地、离线可用、物理级零回放**频域可视化 Web 应用。

通过实时与单句的声学特征闭环反馈，让练习者直接感知腔体共鸣（Vocal Size）、声带闭合轻重（Vocal Weight）与基频语调（Pitch & Intonation），彻底绕开早期回听自己录音的心理阻力，电脑与手机浏览器均可离线打开。

---

## 一、核心目标与硬约束

1. **物理级零回放**：前端代码全程不包含 `<audio>` 播放控件与任何音频输出回放链路；麦克风流与本地参考音频仅用于实时或离线声学特征提取，原始音频缓冲用完即弃。
2. **完全本地与隐私优先**：所有 DSP 计算、参考锚点提取与历史趋势存储均在浏览器本地完成，纯静态产物交付，无后端服务、无网络上传。
3. **多维 Source-Filter 反馈 + 安全护栏**：同时反馈共鸣腔大小、声重、基频与语调起伏，并引入谐噪比（HNR）与喉部放松护栏，防止单纯拉高音高、挤压喉咙或漏气气虚。
4. **轻量可验证架构**：DSP 核心用 Rust 编写并编译为轻量 WASM（目标几十至百余 KB），开发期用 Python `parselmouth`（Praat）建立金标准 Oracle 回归测试，交付后零 Python 运行时依赖。

---

## 二、声学特征体系（Source-Filter 三维框架 + 护栏）

| 维度 | 核心指标 | 声学含义与练习指向 |
| --- | --- | --- |
| **滤波器：Vocal Size（共鸣腔大小）** | $F_1, F_2$、$F_3, F_4$、共振峰平均间距 $\Delta F$ | 反映有效声道长度与腔体明亮度；$F_3, F_4$ 与 $\Delta F$ 对具体元音内容更稳健（典型女声较男声整体上移约 15%–20%）。 |
| **声源：Vocal Weight（声重）** | $H_1 - H_2$（支持共振峰幅值校正 $H_1^* - H_2^*$）、Spectral Tilt（如 $H_1 - A_3$） | 反映声带闭合轻重与高频能量滚降；数值越大代表高频滚降越陡、听感越轻薄柔和。 |
| **基频与语调：Pitch & Intonation** | $f_0$ 中位数、半音起伏跨度 | Size 与 Weight 到位时，165–190 Hz 即可自然落入柔和女中音区；鼓励通过音高起伏而非加重声重来标注重音。 |
| **安全护栏：Guardrail** | HNR（谐噪比）+ 体感提醒 | 检测过度漏气导致的气虚失真，并结合文字提示保持喉部放松、避免挤喉代偿。 |

---

## 三、前端界面规划（3 个核心模块）

1. **2D 声学靶盘（主视觉）**
   - 横轴：共鸣腔/声道大小指标（默认 $\Delta F$，支持切换 $F_1$–$F_3$ 组合视图）；
   - 纵轴：基频 $f_0$（对数/半音刻度）；
   - 光点视觉编码：颜色与光晕大小映射声重（$H_1 - H_2$ / Spectral Tilt）。
2. **自定义参考锚点云团**
   - 支持本地拖入喜欢的参考女声片段（如日常访谈音频）或自己自然状态下的短语音频；
   - 浏览器本地静默解码并提取有效发声帧分布，在靶盘上叠加半透明参考目标云团，随即释放原始音频内存。
3. **双练习模式与护栏**
   - **实时流模式**：低延迟流式刷新，适合练长元音、滑音时即时寻找腔体落位。
   - **单句模式（桌面按住空格 / 移动端长按按钮）**：保持自由说话、不设固定文案干扰，松手后静音零回放输出整句中位数落点、相对参考锚点的偏移方向提示与 HNR 护栏状态，并把数值摘要沉淀为本地历史趋势曲线（仅存储数值统计，不保存音频）。

---

## 四、技术架构与目录规划

```text
hibikase/
├── Cargo.toml           # Rust workspace（dsp-core + dsp-wasm）
├── build.sh             # 编译 release WASM -> web/wasm/hibikase_dsp.wasm
├── serve.sh             # 零依赖 Bun 本地静态预览服务
├── crates/
│   ├── dsp-core/        # 纯 Rust 声学分析库（零依赖，Praat 金标准回归对齐）
│   └── dsp-wasm/        # 裸 C-ABI 轻量 WASM 封装（~91 KB，兼容 AudioWorklet）
├── oracle/              # 仅开发期使用：uv + praat-parselmouth 金标准生成脚本
├── fixtures/            # 合成元音与语音测试切片的 Praat 金标准 JSON fixture
└── web/                 # 零框架静态前端（AudioWorklet + Canvas + PWA + Bun 测试）
```

### Rust DSP 核心算法路线
- **$f_0$ 与 HNR**：复刻 Praat 经典的 Boersma (1993) 归一化自相关算法（含抛物线/sinc 插值与清浊音判决）。
- **$F_1$–$F_4$ 共振峰**：复刻 Praat Burg 流水线——重采样至 $2 \times f_{\max}$（女声常用 11 kHz 对应 5500 Hz 上限）→ 50 Hz 预加重 → 高斯窗 → Burg LPC → 复多项式求根并按带宽筛选 → 轻量平滑/动态规划防 $F_2/F_3$ 跳峰。
- **$H_1 - H_2$ / Spectral Tilt**：结合已检出 $f_0$ 在短时谱中精确定位谐波峰值，提供基础版 $H_1 - H_2$ 与共振峰幅值校正版 $H_1^* - H_2^*$。

---

## 五、分阶段执行路线

- **Phase 0：环境与 Oracle 金标准基线**
  - 确定 Rust + `wasm32-unknown-unknown` 构建环境与 `oracle/` 的 `uv`（`praat-parselmouth`、`numpy`）脚本；
  - 构建合成元音（基频、共振峰真值已知）与多段语音测试集，导出 Praat 金标准 fixture。
- **Phase 1：Rust DSP 核心库与精度对齐**
  - 实现 `dsp-core` 的 $f_0$、HNR、$F_1$–$F_4$ / $\Delta F$、$H_1 - H_2$ / $H_1^* - H_2^*$ 与 Spectral Tilt；
  - 用 `cargo test` 严格卡住与 Praat 金标准的中位数绝对误差、相关系数及边界鲁棒性。
- **Phase 2：WASM 封装与 Web Audio 管线**
  - 编译轻量 `.wasm` 并在 `AudioWorklet` 中打通实时帧分析（控制单帧计算耗时与零 GC 抖动）；
  - 打通本地音频静默解码 → 参考锚点分布提取 → 内存释放流程。
- **Phase 3：静态前端与双端可用性**
  - 完成 Canvas 2D 靶盘、参考云团、实时流/单句模式、偏移提示、HNR 护栏与本地趋势图；
  - 做好移动端竖屏触控与离线缓存（静态文件直接托管或 PWA），完成端到端实测验收。

---

## 六、已确认的起步决策

1. **项目名**：`hibikase`（響かせ，让共鸣自然响起来）。
2. **工具链**：开发期在用户可写目录临时安装 `rustup`（`stable` + `wasm32-unknown-unknown` + `x86_64-unknown-linux-musl`）与 `uv`（`praat-parselmouth`）快速推进；后续需要固化构建环境时再切到独立 Rust 扩展容器。
3. **当前阶段**：**Phase 0–3 最小完整闭环均已实现并通过验证**（Praat Oracle 金标准 + 零依赖 Rust `dsp-core` + 91 KB `dsp-wasm` + 物理零回放 `AudioWorklet`/Canvas/PWA 静态前端）。
4. **首版交互约定**：靶盘横轴默认 $\Delta F$ 并支持切换 $F_1/F_2$ 视图；单句模式保持纯自由说话。

## 七、本地构建、预览与验证命令

```bash
# 1. 编译轻量 WASM（输出 web/wasm/hibikase_dsp.wasm，约 91 KB）
./build.sh

# 2. 启动纯静态本地预览（默认 http://127.0.0.1:4173）
./serve.sh
# Tailscale 跨设备开麦（推荐，自带正式 HTTPS 证书以放行浏览器麦克风与 AudioWorklet）：
# tailscale serve --bg 4173
# 局域网纯 HTTP 预览可传端口与地址：./serve.sh 4173 0.0.0.0

# 3. 运行 Rust DSP 核心回归测试（零系统 gcc 依赖）
RUSTUP_HOME=$HOME/.rustup CARGO_HOME=$HOME/.cargo \
  cargo test -p hibikase-dsp-core --release --target x86_64-unknown-linux-musl -- --nocapture

# 4. 运行 Bun WASM 回归、物理零回放静态审计与静态服务冒烟测试
bun test web/tests/

# 5. （仅开发期）重新生成 Praat (parselmouth) 金标准 fixture
uv run --project oracle python oracle/generate_fixtures.py
```

## 八、GitHub Pages 自动部署

仓库已包含 [.github/workflows/pages.yml](.github/workflows/pages.yml)：每次推送到 `main`（或手动触发 `workflow_dispatch`）时，GitHub Actions 会自动编译 `web/wasm/hibikase_dsp.wasm`、运行 Rust 与 Bun 回归测试（含物理零回放静态审计），并将不含测试文件的纯静态站点部署到 GitHub Pages（自带正式 HTTPS 证书，手机与桌面可直接开麦并离线缓存）。

首次启用只需在 GitHub 仓库的 **Settings → Pages → Build and deployment → Source** 选择 **GitHub Actions**。
