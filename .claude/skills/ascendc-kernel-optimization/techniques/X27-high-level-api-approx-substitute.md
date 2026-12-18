# 近似实现 / 高阶 API 不可用替代 (gelu_sigmoid / Mean lib / workaround)（X27）

## 本质：硬件为什么需要 + 数学/算法原理 + 为什么有效（深挖）

**四条根因，同属"高阶 API 不可用 / 不划算 → 用基础 API 组合或更优机制替代"**。

**根因 A：数学高阶函数无原生 intrinsic（近似替代）**。AscendC 向量单元在 910B2(A2A3) 与 910B3(A5) 上都只暴露 `Intrinsic_vexp` / `Intrinsic_vdiv`（Ascend910B2.ini:106/:112/:214/:220，Ascend910B3.ini:106/:112/:214/:220），**无 `vtanh` / `verf` / `vsigmoid` / `vgelu` intrinsic**（ini 全表无匹配）。因此 gelu_tanh（语义为 `0.5x(1+tanh(√(2/π)(x+0.044715x³)))`）无法直接调一条向量指令完成，必须拆成 vexp+vdiv+vmul 组合。grouped_matmul_activation_quant 的 epilogue 即如此：把 tanh 分支等价改写为 sigmoid 形式 `x/(1+exp(-1.595769121·(x+0.044715·x³)))`，全用 MicroAPI 的 Mul/Axpy/Muls/Exp/Adds/Div 六条基础向量指令落地（block_epilogue_activation_mx_quant.h:635-641）。

**根因 B：高阶 API 有 lib 但调用形式不匹配手写循环（lib 复用替代）**。AscendC 对 reduce 类操作（Mean/Max/Min）提供经硬件调优的 lib 函数（`AscendC::Mean<T,U>` + `MeanParams` + `GetMeanMaxMinTmpSize` host 预算），其内部已是流水优化的 reduce 树。手写 reduce 循环（逐元素 Add 后除 n）在该 lib 既有时要重复造轮子且常更慢。stem_oam_prep_paged_kv 的 `ComputeVBiasOut` 求 V 的均值即直接调 `AscendC::Mean<float,float>`（stem_oam_prep_paged_kv_simd.h:637-642），host 侧 `GetMeanMaxMinTmpSize` 精确算 tmp buffer（stem_oam_prep_paged_kv_tiling_simd.cpp:299）。

**根因 C：高阶 API 单条指令的 mask/rep 上限不覆盖大 shape，分段拼替代**。attention_to_ffn 的动态量化求 per-token abs-max 用 `Max` + `WholeReduceMax` 两段：`Max` 按 `elemPerRefFp32=64` 分段累计（`repsFp32-1` 次，每次 stride=8 rep），尾块（`remsFp32` 元素）再单独一次 `Max`，最后一条 `WholeReduceMax` 收尾（attention_to_ffn.h:300-317）。原因是单条 `WholeReduceMax` 的 mask/rep 上限对大 H（最大 8192）不够，64-elem 分段让 `Max` 指令满 rep 利用率。这是"高阶 reduce lib 装不下大轴 → 用 `Max` 段拼"的替代。

**根因 D：高阶 cube API 对退化 shape（K 极小 / 标量广播）不划算，退到 vector / 广播数组替代**。
- batch_mat_mul_v3 在 arch22（DAV_2201）fp32 ND transB 且 B 倒二轴=1、M/K≤8 时，整个 batch matmul 退化为 vector 计算（`CheckVectorComputationCondition`→`DoVectorTiling`，batch_mat_mul_v3_base_tiling.cpp:373-377 / :1259）；arch35 进一步在 K==1 时 `BatchMatMulV3ToMulTiling` 直接把 batch matmul 降成 broadcast-multiply（matmul2mul_tiling.cpp:88）。K≤8 或 K=1 的 matmul 是访存 bound 而非算力 bound，AIV broadcast-multiply-sum 击败 cube launch 开销。
- allto_allv_quant_grouped_mat_mul 的 pertensor 量化只有一个标量 scale，cube 的 per-group `ptrTable` 机制要数组；kernel 把标量广播成 `expertNum` 长度的 GM 数组再喂 ptrTable（quant_grouped_matmul.h:137-141 GM 布局 / :277-286 标量广播循环 / :296-298 BuildPtrTable）。这是"高阶 quant cube API 只吃数组 → 标量广播成数组"的替代。

**附带 E：FP8 数据通路无中间缓冲需求（寄存器内 cast 替代显式 unpack buffer）**。A5 MicroAPI 的 `LoadAlign<DIST_UNPACK4_B8>` 在 load 一条 FP8 数据时硬件自动按 4 倍宽 unpack 进寄存器，紧接 `Cast<float, fp8_e4m3fn_t, castTraitFp8ToFloat>` 在寄存器域完成 FP8→FP32，无需先落到 UB 中转。这与"近似替代"同源——都是用更基础的原语（load+cast）替代不存在的"FP8 直接参与浮点运算"高阶通路。stem_oam_prep_paged_kv 的 K/V 通路（stem_oam_prep_paged_kv_simd.h:388-391 / :449-452）即如此。

**数学等价性（gelu_sigmoid 近似 gelu_tanh）**。两个公式在零点附近数值接近但不恒等：
- 标准 tanh 近似：`0.5x(1+tanh(√(2/π)(x+0.044715x³)))`
- sigmoid 替代（kernel 实际实现）：`x·σ(1.595769121·(x+0.044715x³)) = x/(1+exp(-1.595769121·(x+0.044715x³)))`

注意 `1.595769121 ≈ 2·√(2/π)`，且 `x·σ(a)` 与 `0.5x(1+tanh(a))` 仅在 `tanh(a) = 2σ(a)-1` 时相等——**该恒等式成立**（`tanh(a) = (e^a-e^-a)/(e^a+e^-a) = 2/(1+e^-2a)-1 = 2σ(2a)-1`，故 `0.5x(1+tanh(a)) = 0.5x·2σ(2a) = x·σ(2a)`）。即令 `a = √(2/π)(x+0.044715x³)`，则 `0.5x(1+tanh(a)) = x·σ(2√(2/π)(x+0.044715x³))`，而 `2√(2/π) ≈ 1.595769121`。**故 kernel 的 sigmoid 公式与 doc 声明的 tanh 公式数学上严格等价，非近似误差来源**——两者数值应一致（差异仅来自 fp32 累加顺序与 bf16 cast）。doc 措辞"近似"指的是相对标准 erf-GELU 而言，非指 sigmoid↔tanh 之间有损。

**为什么有效**。
1. 绕过缺失的 intrinsic：用 vexp/vdiv（两架构都有）拼出 tanh 语义，无需等华为补 vgelu intrinsic。
2. lib 复用吃掉硬件调优：Mean 的 reduce 树是 lib 内部按架构特化的，手写难以超越且更易出错。
3. 段拼规避 mask/rep 上限：`Max`+`WholeReduceMax` 两段让大轴 reduce 不受单指令上限约束。
4. 退化 shape 走 vector：K≤8/K=1 的 matmul 是访存 bound，cube launch 开销不划算，AIV broadcast-mul-sum 反超。
5. 标量广播复用数组机制：pertensor 标量撑成数组喂 cube 的 ptrTable，免单独写一条 pertensor 通路。
6. 寄存器内 cast 省 UB 中转：FP8→FP32 不经 UB 中间 tensor，省一次 UB 读写往返。

**代价**。
- gelu_sigmoid 路径指令数多（6 条 vector 指令 vs 假想 vgelu 1 条），latency 上升；但 epilogue 本身非 cube 主路径，影响有限。
- golden 必须用**同公式同顺序**（见负优化 AC-034），否则全量 FAIL。
- Mean 的 `MeanParams.inner` 须按 BLOCKSIZE 对齐（stem_oam_prep_paged_kv_simd.h:641），host tmpSize 必须匹配（:299），否则 lib 越界。
- ReduceMaxInplace 段拼在 H 非 64 倍数时多一次 `WholeReduceMax`（attention_to_ffn.h:310-313），是必要开销非负优化。
- matmul2mul 的 vector 退化对 N=1 / N 是 256/dtype 倍数 / batchC<128 等场景性能反退（matmul2mul_tiling.cpp:82/96/105），见负优化条件。

## 跨算子呈现（全 manifestations）

| 算子 | 类 | arch | 本算子呈现/变体 | 触发条件 | file:line |
|---|---|---|---|---|---|
| grouped_matmul_activation_quant | gmm | A5（arch35；ops-transformer_AI 仓仅 arch35 目录，无 arch22。注：簇 JSON 标 "A5" 此条正确） | gelu_sigmoid 近似 gelu_tanh：epilogue `VFDoActivationAndQuantForMX` 用 `Mul(inputSqr=input·input)` → `Mul(inputCub=inputSqr·input)` → `Axpy(inputCub, input, GELU_TANH_APPROX_FACTOR=1/0.044715)` → `Muls(·, GELU_TANH_NEG_SQRT_EIGHT_OVER_PI=-1.595769121·0.044715)` → `Exp` → `Adds(+1)` → `Div(x, 1+exp(...))`，寄存器域 fp32 算完再 `Cast<bfloat16_t,float,CAST_FP32_TO_BF16>` | `activationType=="gelu_tanh"`（doc:272 唯一支持值；kernel 无 if 分支，硬编码走此路径） | block_epilogue_activation_mx_quant.h:76-77（常量）/ :620-648（GELU 计算）/ doc:39-49（公式声明）/ doc:80（"近似"声明）/ golden.py:43-44（常量）/ golden.py:171-180（`_gelu_tanh` 同公式） |
| stem_oam_prep_paged_kv（FP8 native unpack + 寄存器内 cast） | attention | A5（arch35；README:156 明确"仅支持 arch35，不支持 arch22"） | K/V cache 从 GM 取 FP8 后，`LoadAlign<fp8_e4m3fn_t, DIST_UNPACK4_B8>` 硬件 4 倍宽 unpack 进 `RegTensor<fp8_e4m3fn_t>`，紧接 `Cast<float, fp8_e4m3fn_t, castTraitFp8ToFloat>` 寄存器域升 FP32，再 `Muls`（乘 kScalar）/`Add`（累加）——全程无 FP8→FP32 的 UB 中转 tensor | kCache/vCache dtype = FLOAT8_E4M3FN（README:33/:148 强制仅 FP8 路径） | stem_oam_prep_paged_kv_base.h:27-29（castTraitFp8ToFloat）/ stem_oam_prep_paged_kv_simd.h:388-391（K unpack+cast）/ :449-452（V unpack+cast） |
| stem_oam_prep_paged_kv（高阶 API AscendC::Mean 复用 lib） | attention | A5（同上） | `ComputeVBiasOut` 求 V 均值直接调 lib：`MeanParams{outter=1, n=numStemBlocks·r_, inner=CeilAlign(n·4, BLOCKSIZE)/4}`，`AscendC::Mean<float,float>(vBiasOutLocal, vFLatOutLocal, meanTempLocal, meanPara)`；host 侧 `GetMeanMaxMinTmpSize(maxKb·r, fp32, fp32, false)` 算 tmp buffer 上下界写进 tiling | V bias-out 计算（`ComputeVBiasOut`，全算子固定路径） | stem_oam_prep_paged_kv_simd.h:636-642（Mean 调用）/ :643-645（V_S/V_S 取标量 vMean）/ stem_oam_prep_paged_kv_tiling_simd.cpp:299（host tmpSize 预算） |
| attention_to_ffn（ReduceMaxInplace 分段 + WholeReduceMax 尾块） | mc2（MoE 分布式通信，纯 AIV vector kernel） | A2A3（arch22，attention_to_ffn.cpp:21）+ A5（arch35，共享头） | 动态量化（`quantMode_==DYNAMIC_QUANT==2`）求 per-token abs-max：`Abs` → `ReduceMaxInplace(count=axisH_)` 内部 `Max` 按 `elemPerRefFp32=64` 分段累计（repsFp32-1 次，stride=8 rep），尾块（remsFp32 元素）单独一次 `Max`，最后 `WholeReduceMax(mask)` 收尾；再 `Muls(dynamicScale=127/absMax)` 缩放 | `quantMode_==DYNAMIC_QUANT`（attention_to_ffn.h:45 常量 `=2`），`ComputeVBiasOut`/`QuantProcess` 全 token 路径（:340-350） | attention_to_ffn.h:300-317（ReduceMaxInplace）/ :344（调用）/ :340-347（DYNAMIC_QUANT 段）/ arch22 entry:attention_to_ffn.cpp:21 include 共享头 |
| allto_allv_quant_grouped_mat_mul（pertensor scale 标量广播） | MC2（集合通信+量化分组矩阵乘融合） | A5（arch35；ops-transformer_AI 仓仅 arch35 目录，无 arch22。注：簇 JSON 标 "A2A3,A5" 与实仓不符，下同） | pertensor 量化仅 1 个标量 scale，cube 的 per-group ptrTable 机制要数组：kernel 在 `Process` 内读 `*((__gm__ float*)xScaleGM_)` 标量，循环 `for i in [0,expertNum)` 广播写进 `ttXScaleRepeatGm_`/`ttWeightScaleRepeatGm_`（expertNumMax 长度），再 `BuildPtrTable` 把广播数组地址喂 ptrTable slot | `PERTENSOR_QUANT_MODE`（编译期宏，a2av_gmm_utils.h:48-52 由 `ORIG_DTYPE_GMM_X_SCALE` 是否为 e8m0 决定）；scale=float32 1D(1) | quant_grouped_matmul.h:36-52（编译期模式选择）/ :137-141（GM 布局）/ :277-286（标量广播循环）/ :296-298（BuildPtrTable 喂 ptrTable） |
| batch_mat_mul_v3（Vector-compute 退化 / matmul2mul） | nn-matmul（BMM，多 aclnn face） | arch22（DAV_2201，base_tiling）+ arch35（matmul2mul） | 两条退化路径：(1) arch22 `CheckVectorComputationCondition`（base_tiling.cpp:1259）→ `DoVectorTiling`：DAV_2201 fp32 ND transB 且 B 倒二轴=1、M/K≤8、aDims=bDims、batch 相等时，整 batch matmul 退 vector broadcast-multiply-sum。(2) arch35 `BatchMatMulV3ToMulTiling::IsCapable`：K==1 时降 batch matmul 为 broadcast-mul，批 axis 平铺到 AIV | arch22: DAV_2201 + transA=0/transB=1 + B[bDims-2]==1 + M,K≤8 + fp32 ND + batchA==batchB（batch_mat_mul_v3_base_tiling.cpp:1154/1164/1192/1199-1201/1218/1224/1250）；arch35: K==1 + a/b/c 同 dtype + ND + batchC≥128（matmul2mul_tiling.cpp:66-110） | batch_mat_mul_v3_base_tiling.cpp:373-377（入口分发）/ :1150-1257（五个 Check 子条件）/ :1259-1280（CheckVectorComputationCondition）/ matmul2mul_tiling.cpp:26（注册）/ :66-110（IsCapable）/ :88（K==1）/ :96（N==1 拒绝）/ :105（N%(256/dtype)==0 拒绝） |

**簇标签修正**。簇 JSON 给 5 个 manifestations 标 `arches` 字段：
- grouped_matmul_activation_quant 标 A5——正确（实仓仅 arch35）。
- stem_oam_prep_paged_kv 标 A2A3+A5——实仓仅 arch35，README:156 明确不支持 arch22，**修正为 A5（arch35）**。
- attention_to_ffn 标 A2A3+A5——正确（arch22 + 共享头，两架构都走同一 `ReduceMaxInplace`，attention_to_ffn.cpp:21 include `../attention_to_ffn.h`）。
- allto_allv_quant_grouped_mat_mul 标 A2A3+A5——实仓仅 arch35 目录（无 arch22），**修正为 A5（arch35）**。
- batch_mat_mul_v3 标 A5+A2A3——正确（arch22 vector 路径 + arch35 matmul2mul 路径两架构都有）。

## shape 驱动选择（阈值 + 为什么）

本簇六 manifestation 的 shape 触发分两类：**硬编码固定路径**（无 host shape 阈值）与 **shape 阈值切换**。

**硬编码固定路径**（根因 A/B/C/E）：
- **gelu_sigmoid（GMM）**：无 if 分支。epilogue 一进入即走 sigmoid 6 指令序列，不依赖 M/N/K shape。触发条件纯算子语义（`activationType=="gelu_tanh"`），shape 仅影响 mask（`UpdateMask<bfloat16_t>(elementNum)`，block_epilogue_activation_mx_quant.h:625）与循环次数（`OneRowRepeatTimes=CeilDiv(n, sizePerRepeat)`，:615）。
- **FP8 unpack（stem_oam）**：由 dtype 触发，非 shape。`LoadAlign<DIST_UNPACK4_B8>` 对所有 FP8 元素一致，maskLen 由 dimQk_/dimV_ 决定（stem_oam_prep_paged_kv_simd.h:380/:444/:477）。
- **Mean lib（stem_oam）**：`n = numStemBlocks·r_` 由 shape 推，但调用形式不变；lib 内部自适配 reduce 树深度。
- **pertensor 标量广播（allto_allv）**：由编译期 `PERTENSOR_QUANT_MODE` 宏触发，非 shape；广播数组长度=expertNum。

**shape 阈值切换**（根因 C/D）：
- **ReduceMaxInplace 段拼（attn→ffn）**：分水岭 `elemPerRefFp32=64`。`repsFp32=count>>6` 决定分段次数，`remsFp32=count&0x3f` 决定是否走尾块 `Max`。H=8192 时 repsFp32=128（127 次段拼 + 1 次 WholeReduceMax），H=64 时 repsFp32=1（不进段拼分支，直接 WholeReduceMax）。**为什么 64**：单条 `Max` 的 mask 上限是 256bit/sizeof(float)=64 元素，分段到 64 让每次 rep 满 mask 利用率。
- **vector 退化（BMM arch22）**：阈值硬编码 `MAX_MK_DIM=8`（batch_mat_mul_v3_base_tiling.cpp:1199）。**为什么 8**：K≤8 时 cube MMAD 的算力优势（高 K 累加）无法发挥，访存与 launch 开销占比上升，AIV 的 broadcast-multiply-sum 反超。M≤8 同理（B 倒二轴=1 意味 B 是行向量，A 是 1×K/M×K 小矩阵）。
- **matmul2mul（BMM arch35）**：阈值 `K==1`（matmul2mul_tiling.cpp:88）。**为什么 K=1**：K=1 时 matmul 退化为 broadcast-multiply（C[m,n]=A[m,1]·B[1,n]），cube 的 K 累加循环退化为 1 步，cube launch 开销不划算，AIV 直接 mul 更快。

**为什么这些有阈值切换**：根因 C/D 是**性能权衡**（大 shape 走高阶、小 shape 走基础），与根因 A/B/E（API 可用性问题，无二选一空间）不同。原生 vgelu/vtanh 两架构都没有，故 gelu 近似任何 shape 都必须走；vector 退化与 ReduceMax 段拼则是 shape 驱动的选路。

## 实现变体对比（A2A3 vs A5 / 算子间差异）

**A2A3 vs A5（基于 ini 真值）**：
- **vexp/vdiv**：两架构**均有**（910B2.ini 与 910B3.ini 各 :106/:112/:214/:220）。故 AC-020 表述"A5 MicroAPI 原生支持 Exp/Div"需精确理解为"两架构 intrinsic 都有，A5 的优势在 MicroAPI 寄存器域可一条指令完成 cast+算术，A2A3 需 UB 中转"——**Exp/Div 本身两架构都原生**。
- **tanh/erf/sigmoid/gelu**：两架构**均无 intrinsic**（ini 全表无匹配）。故近似在两架构都是必需，非 A5 独有。
- **FP8 unpack**：`DIST_UNPACK4_B8` 是 A5 MicroAPI 专属 LoadDist（本仓仅 arch35 目录有此调用），A2A3 的 DataCopy 路径需 UB 中转 unpack。
- **Max + WholeReduceMax 段拼**：A2A3（arch22）与 A5（arch35）共享同一 `attention_to_ffn.h`（arch22 attention_to_ffn.cpp:21 include 共享头），段拼逻辑两架构一致。
- **vector 退化 vs cube**：arch22 用 `CheckVectorComputationCondition`（base_tiling.cpp:1259）走 AIV broadcast-mul-sum；arch35 用 `matmul2mul`（matmul2mul_tiling.cpp）同样走 AIV。两架构退化目标一致（AIV），触发阈值不同（arch22 K≤8、arch35 K==1）。

**算子间差异**：
- GMM 的"近似"是**数学函数级**替代（tanh→sigmoid 公式改写），改变的是指令序列；
- stem_oam 的"FP8 cast"是**数据通路级**替代（无中间缓冲），改变的是搬运路径；
- stem_oam 的"Mean lib"是**实现风格级**替代（手写 reduce→lib 调用），改变的是代码组织；
- attn→ffn 的"ReduceMax 段拼"是**指令上限规避级**替代（单条 lib 装不下大轴→分段），改变的是指令编排；
- allto_allv 的"标量广播"是**数据形态适配级**替代（标量→数组喂 cube 机制），改变的是数据准备；
- BMM 的"vector 退化"是**计算单元切换级**替代（cube→vector），改变的是算力调度。
六者共同点：都因"高阶 API 不可用或不划算"而退到更基础的原语组合。

## 收益

- **gelu_sigmoid（GMM）**：使 gelu_tanh 在无 vgelu/vtanh intrinsic 的芯片上可跑；6 条 fp32 向量指令在 epilogue 阶段（每 M 行 × CeilDiv(N, sizePerRepeat) 次）相对 cube MMAD 主路径开销占比小。未量化具体 ms（未 trace profiling）。
- **FP8 native unpack（stem_oam）**：省 FP8→FP32 的 UB 中转 tensor，K 通路（:388-393）unpack 后直接 Muls+Add 累加进 `kGropSumReg`，V 通路（:449-452）同理。UB 占用减少 `stemBlockSize·dimQk·sizeof(float)` 量级（fp8→fp32 4 倍膨胀的开销被寄存器域吸收）。
- **Mean lib（stem_oam）**：替代手写 reduce，省逐元素 Add 循环 + 标量除 n 的代码；lib 内部按架构特化 reduce 树，tmp buffer 由 host 精确预算（:299），UB 占用可控。
- **ReduceMaxInplace 段拼（attn→ffn）**：让单指令 mask 上限（64 elem）不制约大 H（8192）的 per-token abs-max；64-elem 分段让 `Max` 每次 rep 满 mask 利用率，相对"逐元素比较循环"指令数下降约 64×。
- **pertensor 标量广播（allto_allv）**：复用 grouped_matmul 的 per-group ptrTable 机制，pertensor 仅广播一次标量为 expertNum 长数组，免去为 pertensor 单写一条 cube 量化通路；广播数组在 GM workspace（quant_grouped_matmul.h:139-141），不占 UB。
- **vector 退化 / matmul2mul（BMM）**：K≤8/K=1 的退化 matmul 走 AIV broadcast-mul-sum，省 cube launch 开销；arch22 的 vector 路径对退化 shape 相对 cube 有净收益（具体倍数未 trace profiling），arch35 matmul2mul 同理。

## 负优化条件

- **gelu 路径近似非"近似误差累积"来源**：见负优化 AC-020。kernel 与 doc 公式数学等价（见上文"数学等价性"推导），golden.py:171-180 已对齐同公式同顺序。若 golden 误用 `0.5x(1+tanh(...))` 标准 torch 公式而非 `x/(1+exp(...))` sigmoid 形式，**理论上应等价**但 fp32 累加顺序差异在 near-zero 区可能放大 max_rel——仍需 golden 严格复刻 kernel 的 `Axpy→Muls→Exp` 顺序（golden.py:175-178 已做到）。
- **AC-034 epilogue fp32 乘法顺序**：GMM epilogue 含 GELU+多步量化乘法（scale→perToken→cast FP8），golden 顺序须与 kernel 一致；尤其 scaleAlg=1 cuBLAS 路径（block_epilogue_activation_mx_quant.h:664-665 `ComputeMaxExpcuBLAS`/`ComputeScalecuBLAS`）多步 Sub/Select/ShiftRight，near-zero 元素易放大。
- **Mean lib tmpSize 不匹配**：若 host `GetMeanMaxMinTmpSize` 的入参（`maxKb·r`, fp32, fp32, false）与 kernel 实际 `n=numStemBlocks·r_` 不一致，lib 越界。当前 host 用 `maxKb_`（上界）保守预算，kernel 用实际 `numStemBlocks`，安全。
- **ReduceMaxInplace 尾块分支**：H 恰为 64 整数倍（`remsFp32=0`）时尾块 `Max`（attention_to_ffn.h:310-313）不进，无浪费；H 非 64 倍数时多一次 `WholeReduceMax`，但已是必要开销非负优化。
- **matmul2mul 拒绝条件**（matmul2mul_tiling.cpp:66-110，任一不满足即退回 cube）：a/b/c dtype 不一致（:68）/ NZ format（:72）/ batch 不等（:76）/ batchC<128（:82，AIV 填不满）/ hasBias（:85）/ K≠1（:88）/ N∈(BLOCK_BYTE/dtype, 256/dtype]（:92，小 N 走特殊优化）/ N==1（:96，部分 case 劣化）/ N%(256/dtype)==0（:105，cube 能用满 vector lane）/ UB 超限（:99-104）。**误以为 K=1 一定走 matmul2mul 是负优化方向**——batchC<128 或 N=1 等场景仍退回 cube。
- **TilingKey≠量化模式选择源（allto_allv negopt）**：pertensor/mx 分支由编译期 `ORIG_DTYPE_GMM_X_SCALE` 宏选（a2av_gmm_utils.h:36-52），TilingKey 只编码 transGmmWeight/transMmWeight/commMode。误改 TilingKey 切 quant 模式=负优化。
- **pertensor 标量广播仅 PERTENSOR 模式**：MX 模式不走此路径（scale 是 3D e8m0），若误在 MX 路径期待标量广播会落空。

## debug 失效模式（related_negopt 相关 AC-0xx）

| AC | 算子 | 触发场景 | 与本簇关系 |
|---|---|---|---|
| AC-020 | grouped_matmul_activation_quant | gelu_erf_tanh 手写近似 910B2 | **直接相关**。本簇近似即 AC-020 的实现：epilogue:637-641 用 Exp+Div 实现，未 clip；doc:80 明确声明。golden 必须按 sigmoid 公式（非标准 tanh torch 公式）否则全量 FAIL |
| AC-034 | grouped_matmul_activation_quant | fp32 epilogue 乘法顺序相对误差 | **强相关**。GELU 后续量化乘法顺序与 golden 不一致致 near-zero 放大；当前 kernel scaleAlg 0/1 各有独立 ComputeMaxExp/ComputeMaxExpcuBLAS 路径（:660-665），golden.py 顺序须逐路径核对 |
| AC-016 | grouped_matmul_activation_quant | mixed_aic_aiv_coreidx_crosscore_hang | 弱相关。1C2V MIX 模式 epilogue 在 AIV 侧，近似计算本身不引入 flag 协议问题，但若 AIC 提前 return 而 AIV 仍进 epilogue 会挂死 |
| AC-023 | grouped_matmul_activation_quant | int8_cube_b_l1_l0b_stride_contract | 无直接关系（cube 路径 L0B stride，与 vector epilogue 近似无关） |
| AC-031 | grouped_matmul_activation_quant | k_padded_65536_a_stride_limit | 无直接关系（L0A transA 路径，本算子 transA 恒 false） |
| AC-008 | grouped_matmul_activation_quant | datacopypad_blocklen_byte_alignment | 无直接关系（epilogue 写回 GM 的 DataCopyPad，与近似计算无关） |
| AC-045 | grouped_matmul_activation_quant | mix_multi_entry_function_key_metadata_mismatch | 无直接关系（本算子单 entry 2 TilingKey 模板，无多 entry 风险） |
| AC-010 | stem_oam_prep_paged_kv | paged_kv_tile_size | 无直接关系（tile size，与 FP8 unpack / Mean lib 无关） |
| AC-038 | stem_oam_prep_paged_kv | fetch_eventid_inner_loop_wrap | 无直接关系（EventMsg 在 inner loop，与近似无关） |
| AC-037 | stem_oam_prep_paged_kv | scalar_setvalue_cross_pipeline_sync | 无直接关系（CopyInKVCache scalar 同步，与 Mean lib / FP8 cast 无关） |
| AC-005 | attention_to_ffn | gm_forward_fence（GM→UB→GM 转发缺 MTE2_MTE3/MTE3_MTE2 fence） | 弱相关。`SendTokenToFFNByTokenIdx`（attention_to_ffn.h:440）是 GM→UB→GM 转发，与 ReduceMax 近似计算无直接关系，但同算子同 kernel |
| AC-008 | attention_to_ffn | datacopypad_blocklen_byte_alignment | 无直接关系（DataCopyPad blockLen 字节对齐，与 ReduceMax 近似计算无关） |
| AC-012 | attention_to_ffn | multi_task_pipeline_drain（MTE3 异步写回复用 UB） | 无直接关系（SendTokenToFFN 循环 :531 多 task 排空，与 ReduceMax 无关） |
| AC-016 | attention_to_ffn | while-flag 自旋 hang 风险（attn↔ffn flag 协议） | 无直接关系（跨 rank flag 协议，与 ReduceMax 近似计算无关） |
| AC-028 | attention_to_ffn | gm_to_ub_tbuf_mte2_v_event（直接 TBuf GM→UB→V） | 无直接关系（QuantProcess :320 中 smoothScales GM→UB→Mul 的 MTE2_V 同步，与 ReduceMax 段拼无直接关系，但同函数 QuantProcess 内） |
| AC-037 | attention_to_ffn | scalar_setvalue_cross_pipeline_sync | 无直接关系（scalar SetValue/GetValue 跨流水同步，与 ReduceMax 近似计算无关） |
| window 字节粒度写回×量化 pad（attn→ffn 特化） | attention_to_ffn | hCommuSize_=axisH·1(int8)+SCALE_PARAM_PAD_SIZE(128B) | 无直接关系（量化输出 window 写回布局，与 ReduceMax 近似计算无关） |
| TilingKey≠量化模式选择源（allto_allv negopt） | allto_allv_quant_grouped_mat_mul | 误按 TilingKey 找 pertensor/mx 分支 | **强相关**。pertensor 标量广播由编译期 `PERTENSOR_QUANT_MODE` 宏（a2av_gmm_utils.h:48-52）选，非 TilingKey。debug 时若按 TilingKey 找会落空 |
| expertNum 自动推导非"越大越好"（allto_allv negopt） | allto_allv_quant_grouped_mat_mul | perRankTotalMN≥20MB 强返 4 | 弱相关。pertensor 广播数组长度=expertNum，expertNum 推导错会撑爆广播区，但广播本身只是写 expertNum 个 float |
| STREAM_K disabled by deterministic_level>1 | batch_mat_mul_v3 | arch35 StreamK 被 deterministic_level 拒绝 | 无直接关系（StreamK split-K，与 vector 退化 / matmul2mul 无关，是 cube 路径的另一支） |
| fp32 K>2,000,000 precision cap on StreamK | batch_mat_mul_v3 | arch35 fp32 大 K 走 BASE 不走 StreamK | 无直接关系（StreamK 精度上限，与 vector 退化无关） |
| Tensor-API forced to BASIC for fp32 split-K | batch_mat_mul_v3 | arch35 fp32 大 K 强制 BASIC | 无直接关系（apiLevel=BASIC 是 Blaze tensor kernel 退化，与 vector 退化路径不同） |
| MultiBatchOut requires singleCore<=base | batch_mat_mul_v3 | arch22 batch 内循环禁用条件 | 无直接关系（MultiBatch 是 cube 路径，与 vector 退化互斥分支） |
| AL1 full-load whitelist hardcode (1500,1,128) | batch_mat_mul_v3 | arch22 transB fp32 硬编码白名单 | 弱相关。M=1,K=128 接近 vector 退化的 K≤8 边界外（K=128>8），走的是 cube L1FullLoad 不是 vector 退化，二者互斥 |
| MIXND2NZ needs SetScheduleMode(1) SyncAll | batch_mat_mul_v3 | arch22 非对齐路径 SyncAll 死锁 | 无直接关系（非对齐 ND2NZ 是 cube 路径同步，与 vector 退化无关） |
| MultiBatch nd2nz workspace grows beyond L2 | batch_mat_mul_v3 | arch22 batch axis 切分 | 无直接关系（cube workspace，与 vector 退化无关） |
| absence-of-execution != path-not-taken | batch_mat_mul_v3 | cube 逻辑在 AIV 跑不到 | **强相关**。vector 退化路径正是 `if ASCEND_IS_AIV { return; }`（cube 入口）的反面——debug 时若 PRINTF 在 cube 逻辑不出现，可能跑在 vector 退化路径上（vector kernel 不进 cube mmad），非逻辑 bug |
| stale tiling key fingerprint | batch_mat_mul_v3 | TilingKey 模板实例错配 | 无直接关系（stale binary，与 vector 退化机制无关，但影响是否进 vector 分支） |

## 硬件约束（ini 真值）

来源：`./AscendC_platform/`（CLAUDE.md §7 规定规格原始数字只认 ini）。

| 约束 | 910B2 (A2A3) | 910B3 (A5) | 对本簇的影响 |
|---|---|---|---|
| `Intrinsic_vexp` (fp16/fp32) | 有（Ascend910B2.ini:112/:220） | 有（Ascend910B3.ini:112/:220） | gelu_sigmoid 的 `Exp` 指令两架构都可原生执行 |
| `Intrinsic_vdiv` (fp16/fp32) | 有（Ascend910B2.ini:106/:214） | 有（Ascend910B3.ini:106/:214） | gelu_sigmoid 的 `Div` 指令两架构都可原生执行 |
| `Intrinsic_vtanh` | **无**（ini 全表无匹配） | **无**（同） | 必须用 Exp+Div 近似 tanh——本簇根因 A |
| `Intrinsic_verf` | **无** | **无** | erf-GELU 同样不可直接实现，故选 tanh 近似路径 |
| `Intrinsic_vsigmoid`/`vgelu` | **无** | **无** | 无直接 GELU 指令，6 指令序列是唯一选择 |
| `Max`/`WholeReduceMax` mask 上限 | 256bit/sizeof(dtype)（单条 mask 64 elem fp32） | 同（arch22/arch35 共享头 attention_to_ffn.h:305 `elemPerRefFp32=64`） | 大 H（8192）必须段拼——本簇根因 C；H=8192→repsFp32=128 段 |
| FP8 `LoadAlign<DIST_UNPACK4_B8>` | 未 trace（A2A3 无此 MicroAPI LoadDist） | arch35 kernel 独有（stem_oam_prep_paged_kv_simd.h:388/:449） | FP8 native unpack 仅 A5 路径；A2A3 走 UB 中转（本仓 stem_oam 无 arch22 实现，未 trace A2A3 FP8 路径） |
| AIV core 数（matmul2mul batchC 阈值） | 见 ini（arch22 用 `compileInfo_.aivNum`） | 见 ini（arch35 同） | matmul2mul 要求 batchC≥128（BASIC_BLOCK_SIZE_128）填满 AIV；core 数不足时退化回 cube |

**ini 真值结论**：vexp/vdiv 两架构对称存在，tanh/erf/sigmoid/gelu 两架构对称缺失。故 gelu 近似在两架构都是"必需"而非"A5 才需"。A5 的真实优势在 MicroAPI 寄存器域（Cast/LoadAlign/StoreAlign 一条指令完成 unpack+cast+pack）与 FP8 通路（DIST_UNPACK4_B8），不在 Exp/Div 是否原生。簇 JSON 与 AC-020 的"A5 原生支持 Exp/Div"措辞按 ini 真值修正为"两架构 Exp/Div 均原生，A5 优势在寄存器域表达力"。ReduceMax 段拼的 64-elem mask 上限是向量单元硬件固有（256bit 单指令），两架构一致，非 A2A3 vs A5 差异点。

**未 trace 项**：A2A3 架构的 FP8→FP32 通路（本仓 stem_oam 无 arch22 实现，无法 trace）；gelu_sigmoid 在 A2A3 上的指令选择（本仓 GMM 仅 arch35，A2A3 gelu 实现未 trace）；ReduceMaxInplace 在 arch22 vs arch35 的 `Max` 指令 latency 差异（共享头但底层 intrinsic 实现可能不同，未 trace profiling）。若需补 A2A3 trace，须另寻含 arch22 的算子仓。
