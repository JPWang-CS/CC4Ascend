# Attention 类 TilingKey 分支总表

跨 41 个 attention 类算子的 TilingKey / dispatch 模板 / 选择条件 / trace。按子类分组，每子类内按算子。

trace 真源：`ops-transformer_AI/attention/${op}/op_host/op_tiling/` 设 key，`op_kernel/*.cpp` 读 key。

约定：
- `key 设：file:line` 指 host tiling 调 `SetTilingKey(...)` 或 `GET_TPL_TILING_KEY(...)`
- `key 读：file:line` 指 kernel 入口 `TILING_KEY_IS(...)` / `REGISTER_TILING_FOR_TILINGKEY` / `ASCENDC_TPL_SEL`
- "恒 0/死代码" = host 永不赋值或 kernel 入口硬编码屏蔽
- "未 trace" = trace JSON untraced 段明确标注

---

## FA prefill/训练（base 子类）

### flash_attention_score（A2A3 多模板 + A5 单模板）

A2A3（arch22，general.cpp prio 90<94<95<96<97<98，高 prio 先匹配 IsCapable）：

| 分支 | TilingKey 字段 | 选择条件 | dispatch 模板 | trace |
|---|---|---|---|---|
| EmptyTensor | KernelTypeKey=1 (bit0) | 空输入 S==0 | FlashAttentionScoreEmptyTensor<half/float/bfloat16_t> | 设 general.cpp:4629；读 flash_attention_score.cpp:397/402-415 |
| VarLen TND | UB0=S1 UB1=S2 Block=NONE Layout=TND | inputLayout=='TND' 且不满足 SameAB 阈值 | FlashAttentionVarLenScore | 设 general.cpp:3908；读 cpp:458 |
| TNDSameAB | UB0=S1 UB1=NONE Block=NONE Layout=TND | TND 且 isSameAB（B≥4&accumS1≥8192&accumS2≥8192&s1≥512&s2≥512）或（s2>5120&s1>5120），非 FP32/n1==n2==1 | FlashAttentionVarLenScoreSameAB | 设 general.cpp:3896；读 cpp:420 |
| SameAB | UB0=S1 UB1=NONE Block=NONE | 非 FP32 且 ((D%16≠0‖D==96)&S2≥512) 或 (S2>1024&128<D<196) 或 (D==64&S2 非对齐&2048<S2<18432)；D==192&BNSD&全对齐→MmPolicy UNSPLITK | FlashAttentionScoreS1s2Bn2gs1SameAB | 设 general.cpp:3664；读 cpp:478 |
| S1S2 | UB0=S1 UB1=S2 | D≠d2Size 或 S2>1024 | FlashAttentionScoreS1s2Bn2gs1 | 设 general.cpp:3374/3388；读 cpp:514 |
| S1 | UB0=S1 UB1=D | S2≤1024 且 (S2>128 或 N2*G*S1*S2 超 L1 或 N2*G*alignS1*alignS2 超 65536*2) | FlashAttentionScoreS1Bn2gs1 | 设 general.cpp:2879/2830；读 cpp:552 |
| B（兜底） | UB0=NONE UB1=NONE Block=B | 不满足上述；alignedS2≤128(HIGH_PERF_SUPPORT_S2_BASIC=128) | FlashAttentionScoreBn2gs1s2B | 设 general.cpp:3124/3137；读 cpp:638 |

A5（arch35，basic.cpp 单模板）：

| 分支 | TilingKey 字段 | 选择条件 | dispatch 模板 | trace |
|---|---|---|---|---|
| Const（单模板） | Impl_Mode/Layout/S1Tpl/S2Tpl/DTpl/DvTpl/PseMode/hasAtten/hasDrop/hasRope/outDtype/regbase=1/optionalDn | npuArch==DAV_3510 | FlashAttentionScoreTilingBasic → FlashAttentionScoreKernelTrain | 设 basic.cpp:81 CalcS1S2BasicBlock + :158 GetTilingKey；读 _apt.cpp:68 → entry_regbase.h:88 → kernel_train.h |
| VarLen | 同 Const + TND | TND layout | FlashAttentionScoreTilingVarLen | 设 varlen.cpp:83/:205；读同 Const kernel |

### flash_attention_score_grad（反向，5 GEMM）

A2A3（arch22，prio 1002<1001<11000<15000<15500<16000，高 prio 先匹配）：

| 分支 | TilingKey（TILING_KEY_VAR & 0x1FFF/0xFFF） | 选择条件 | dispatch 模板 | trace |
|---|---|---|---|---|
| empty | 0x0 (FAG_EMPTY_TILING_KEY) | IsEmptyOutput 或 IsTndAllSeqLenZero | FlashAttentionScoreGradEmptyTensor（清零 dq/dk/dv） | 设 tiling.cpp:139；读 cpp:508-526 |
| basic_det | 0x1999 | prio 1002；UB0/UB1/Block=9&IsDeterministic==1 | FlashAttentionScoreGradBasicDet（DeterSparse NO_DETER/OLD/DENSE/CAUSAL/BAND） | 读 cpp:643；DeterSparse 映射 tiling_normal_regbase.cpp:790-814 |
| basic/MLA | 0x999 | prio 1001；TND&非FP32&非deter&无 pse/drop&sparse∈{0,2,3} | FlashAttentionScoreGradBasic | 读 cpp:646 |
| ngs1s2_bn | 0x199 | prio 11000；非FP32&g==1&sKVAlign≤1536&gSqSkvSize≤BEST_BASIC_BLOCK | FlashAttentionScoreGradUngs1s2Bbn | 读 cpp:587 |
| s1s2_bn2 | 0x134 | prio 15000；S1<1024&S2<1024&非TND-deter&BN2 可开满核 | FlashAttentionScoreGradS1s2Bn2 | 设 s1s2_bn2.cpp:152；读 cpp:547 |
| s1s2_bn2gs1s2 SameAB | 0x1434 | prio 15500；非FP32+(sink 或 TND 平均 seq≥SAB_TND_SIZE=1024)+d==128+b∈[1,16]+g≥4+t1==t2+sparse∈{0,3}+keepProb≈1+无 pse/drop | FlashAttentionScoreGradS1s2Bn2gs1s2SameAB | 设 sab.cpp:109；读 cpp:540 |
| s1s2_bn2gs1s2 | 0x1434 (IsSameAB=0) | prio 16000（最高）；仅排除 sink，通用主路径 | FlashAttentionScoreGradS1s2Bn2gs1s2 (3-matmul mm1/mm3/mm4) | 设 s1s2_bn2gs1s2.cpp:152；读 cpp:543 |
| bngs1s2_b | 0x099 | prio 10000；非FP32&沿 B 轴分核；BF16/BSH 有 NotAligned15/16 + D72/88 特化 | FlashAttentionScoreGradUngs1s2Bb | 读 cpp:615 |

A5（arch35 regbase）：

| 分支 | TilingKey | 选择条件 | dispatch 模板 | trace |
|---|---|---|---|---|
| empty_regbase | GET_TPL_TILING_KEY(1,...,1) IsEmptyTensor bit0=1 | DAV_3510 + IsEmptyOutput | FlashAttentionScoreGradEmptyTensorRegbase（清零） | 设 tiling.cpp:511-514/237；读 _apt.cpp:55-75 |
| BN2GS1S2/BN2/BN2S2 | GET_TPL_TILING_KEY(0,splitAxis,...) SplitAxis bit3-1 | DAV_3510 非空；BN2 多基本块遇无效行/列回退 BN2GS1S2 | FlashAttentionScoreGradKernel / KernelDeter | 设 tiling_normal_regbase.cpp:602/:691/:674-690；读 _apt.cpp:76-83 → entry_regbase.h:224-287 |

### prompt_flash_attention（A2A3 高阶 API + A5 regbase + 310P）

| 分支 | TilingKey | 选择条件 | dispatch 模板 | trace |
|---|---|---|---|---|
| EMPTY_KV | 20 (EMPTY_KV_TILING_KEY) | KV tensor 空 | PromptFlashAttentionEmptyTensor / PromptFlashAttentionDummy(arch38) | 设 tiling.cpp:4045；读 arch22.h:792 / arch38 entry_regbase.h:101 |
| FP16 CVDIFF 主路径 | base 1012 + flags（+600 HighPrecision/+100 BF16/+1e5 BSH/+1e6 enableMatmulNorm/+2e6 SPLIT_CUBE/+1e7 PA/+1e8 prefix/+400200000000 MSD） | splitD!=1 & isDNoTail & CVDIFF & fp16/bf16 | PromptFlashAttentionS1s2Bns1X910 (PFAType<layout,half,...,MM_TYPE,prefix,MSD>) | 设 tiling.cpp:567-594；读 arch22.h:268-351；x910_base.h:52-58 MatMulType→CFG_MDL/NORM/IBSHARE_NORM/PA |
| KVINT8 antiquant | +8e11 antiquant flag | Q=fp16 & KV=int8 | INVOKE_PFA_KVANTIQUANT_OP_IMPL | 设 tiling.cpp:5287；读 arch22.h:370-410 |
| FP8(MSD) | +400200000000 / +400300000000 | hasKey/ValueAntiquantScale → enableMsd=true | PromptFlashAttentionS1s2Bns1X910 (MsdMode::MSD_ON)，mmOutputType=int32 | 设 tiling.cpp:5295/593；读 arch22.h:394-405；x910_base.h:224 |
| INT8 后量化 | +20000 | outputDataType==DT_INT8 | INVOKE_PFA_INT8_OP_IMPL（注入 deq/quant_scale） | 设 tiling.cpp:555-557；读 arch22.h:427-515 |
| BnsTilling NS no-tail/tail | base+010/011/015/016 | 非 CVDIFF；seqLen%tileSize==0 走 no-tail 省 tail 分支 | PromptFlashAttentionBNSTillingNSNoTail/NSTail/NSWithBNSDNoTail/Tail | 设 tiling.cpp:673-678/543；读 arch22.h:238-267 |
| BF16 | +100(input)/+1e4(out) | inputDataType/out==BF16 | PromptFlashAttentionS1s2Bns1X910 (bfloat16_t) | 设 tiling.cpp:546/571；读 arch22.h:625-649 |
| INT8 Q | +200 | inputDataType==INT8 | PromptFlashAttentionS1s2Bns1X910 (int8_t) / BnsTillingNS | 设 tiling.cpp:549；读 arch22.h:724-790 |
| BaseApi | 2000000002004.../2000000000004010112 | CVDIFF_BASE_API & HighPrecision & !pse → NoMask；MLA(d!=dv‖d>256) → MLA；BF16 +1e10/int8 KV +1e11 | PromptFlashAttentionBaseApiHighPrecisionNoMask/HighPerformance/HighPrecisionV/BaseMLA/BaseMLAHighPrecision | 设 tiling.cpp:600-637；读 arch22.h:282-287/347-350 |
| TND MLA VarLen | BENCHMARK_TILING_KEY_0..3 + 1e18 + KVCACHE_NZ/ND + layout | headSize>256 或 headSize!=headSizeV → CVDIFF_MLA；valueD≤128→KEY_3(nomask)/2(mask)，=192→KEY_1(nomask)/0(mask) | PromptFlashAttentionVarLenScoreSameAB / BaseApi (MLAGeneralTilingData) | 设 tiling.cpp:4933-4953/6520；读 arch22.h:571-624 |
| 310P | 12288 base +10000(非BNSD)+600(fp16 highprec)+100000(atb) | curShortSocName==ASCEND310P | PromptFlashAttentionS1s2Bns1X310 / PromptAttentionPrefill (NZ) | 设 tiling.cpp:530-539；读 arch22.h:33 #else；x310.h:27 |
| A5 Regbase | DSize 高位(1e12)+SInner(1e13)+SOuter(1e14)+DN(4e7)+PA(2e7)+IFAMLA(3e7)+base 1012 | arch38 DAV_5102；D 按对齐 64/128/256/512/576 编译期特化 | BaseApi::FlashAttentionScoreKernelInferRegbaseV2 | 设 arch38.cpp:3199/2850-2902/4172；读 entry_regbase.h:76-100 |

注：enableIFAMLA / enableIFA 的 shape 阈值未 trace（arch38 enableIFAMLA 赋值点未深 trace）；DSPLIT(400/300) 触发场景未 trace。

### flash_attn（A5-only，4 字段编码）

| 分支 | TilingKey 字段 | 选择条件 | dispatch 模板 | trace |
|---|---|---|---|---|
| config 0/2 (D=64/128 默认) | InOutLayout\|KvLayout\|HasAttenMask\|Config | D=64/128 且 sOuterFactor==SOUTER_64；useDn=!hasAttenMask&&(config==0\|\|config==2) | FlashAttentionNoQuantGqaKernelDn | 设 flash_attn_tiling.cpp:140-141；读 flash_attn.cpp:152-166 |
| config 1/3 (短query长KV宽窗口) | 同上 Config=1/3 | D=64/128 且 maxSeqQ≤64&maxSeqKv>128&winLeft+winRight>128 → sOuter=32/sInner=256；强制 useDn=false | FlashAttentionNoQuantGqaKernelNd | 设 arch35 tiling:141-143；fa_adjust_sinner_souter.h:62-76 |
| config 4 (D=256) | Config=4 | qkHeadDim==256 强制 sOuter=32/sInner=256 | FlashAttentionNoQuantGqaKernelNd | 设 arch35 tiling:144-145；fa_adjust_sinner_souter.h:78-81 |
| layout | InOutLayoutType 0/1/2/3 | outLayout&qLayout 组合（BSND/BNSD/TND/BNSD_BSND） | 决定 qGmFormat/outUbFormat | 设 arch35 tiling:153-166；读 flash_attn.cpp:39-66 |
| kvLayout | KvLayoutType 0/1/2/3 | pageAttentionFlag & kv FaLayout（CONT/PA_BBH/PA_BNBD/PA_NZ） | 4 种 GetKVGmFormat | 设 arch35 tiling:168-177；读 flash_attn.cpp:68-83 |
| hasAttenMask | HasAttenMask | maskMode==NO_MASK→0 否则 1；强制 useDn（有 mask 走 ND） | HAS_MASK constexpr → CalcCurS2StartEndWithSparse vs NoSparse | 设 arch35 tiling:184；读 kernel_dn.h:307-311 |
| FlashDecode reduce | （运行时 metadata 驱动，非 TilingKey 分支） | 各核算 partial O+lse 写 GM → SyncAll → FD reduce | FiaBlockVecFlashDecode | 设 kernel_noquant_gqa_dn.h:586-596；fia_block_vec_flashdecode.h:41 |

注：AICPU 侧 FAMetadata/FDMetadata 逐核切分生成逻辑未 trace。

---

## FA 推理 decode/infer（base 子类）

### incre_flash_attention（A2A3 perfMode 分流 + 310P + A5 委托 PFA）

TilingKey = `modeVal*1e16 + perfMode*1e15 + dtype组合 + layout + (pa+splitKV+antiquant)`。

| 分支 | TilingKey | 选择条件 | dispatch 模板 | trace |
|---|---|---|---|---|
| BMM_ALL_BY_VEC | modeVal=1/2 + perfMode=1 | 非PA&非sysPrefix&GQA group==1&headDim≤512&Q/KV/OUT 全 FP16（check.cpp:1241） | IncreFlashAttentionAttenAllVecNew（纯 Vector matmul） | 设 tiling.cpp:714；读 arch22.h:263；allvec_new.h:70 |
| C1_V1 | modeVal=1 + perfMode=2 | perfMode==NORMAL & B*N_kv*2≤aivNum(910B1:48) & 非 splitKV & 非 sysPrefix（check.cpp:1261） | 同 NORMAL kernel class（1:1 用满 vec 核） | 设 tiling.cpp:3490/722；读 arch22.h:276+ |
| CUBE_VIEW_MM (Preload) | modeVal=1/2 + perfMode=3 | headDim==128 & nNumOfQInOneGroup≤16 & 非sysPrefix & B*N_kv*s2Loop>128 & 非innerPrecise高精度（check.cpp:1050-1110） | IncreFlashAttentionAttenPreload（PRE_LOAD_NUM=4 N-Buffer 软件流） | 设 tiling.cpp:715；读 arch22.h:279+；preload.h:85 |
| CUBE_VIEW_MM_MLA | modeVal=1/2 + perfMode=5 | ropeFlag_(query_rope/key_rope 存在)；全量化 Q=INT8 强制 PA+KV NZ | IncreFlashAttentionAttenPreloadMla（ifa_service_matmul_full_quant.h，MIX_AIC_1_1） | 设 tiling.cpp:710；读 arch22.h:2089+ |
| CUBE_VIEW_MM_DD | modeVal=1.6e18 + perfMode=6 | BF16+KVINT8+PA+NZ+antiquant(PER_CHANNEL/PER_TOKEN) & 非TND & 无 antiquant_offset & headDim*numKvHeads<65536（check.cpp:1111） | IncreFlashAttentionAttenPreloadDD（双 buffer/MSD DD） | 设 tiling.cpp:708；读 arch22.h:1503+ |
| NORMAL/SHAPREFIX | modeVal=1/2 + perfMode=0 | 以上都不命中 | IncreFlashAttentionAttenSplitBbn2s2Us2（C+V 顺序流水）；sysPrefix 走 INVOKE_IFA_GENERAL_OP_IMPL_PREFIX | 设 tiling.cpp:706-718；读 arch22.h:276+ |
| FlashDecode (SplitKV) | （所选 perfMode 的 key + 十万位 splitKvVal=1） | BN2≤0.4×核数(普通)/0.5(CV) & (G==1 或 maxActualseq≥2048)；2048 经验值（check.cpp:1021/1043） | 同 perfMode kernel class（FLASH_DECODE=true 模板参），SyncAll+CombineSplitKVRes | 设 check.cpp:988/1021；读 preload.h:4076/:2050 |
| ATB mode | modeVal=3 | atbRunFlag_ | IncreFlashAttentionAttenSplitBbn2s2Us2(ATB 变体，IncreFlashAttentionTilingAtbDataV2) | 设 tiling.cpp:3424；读 arch22.h:260-261 |
| 310P | （310P 独立 tilingKey=12288 系） | socVersion==310P；GQA→CUBE_VIEW_MM 否则 BMM_ALL_BY_VEC（check.cpp:1186） | UnpadPagedAttentionDecoder / UnpadFlashAttentionDecoder / Cube310PKvQuant | 设 tiling.cpp:701；读 arch20/unpad_*.h:44/1258 |
| A5（arch38） | （委托 PFA regbase key） | __NPU_ARCH__==5102 | prompt_flash_attention_FIAS_regbase（复用 PFA 的 A5 regbase 实现） | 读 incre_flash_attention.cpp:58/#if 5102 |

注：CUBE_VIEW_MM_FULL_LOAD(4) 实际无 kernel 入口 dispatch，EnableCubeViewMMFullLoad 永远 return false（疑似死代码/仅 FIA 调用）。

### fused_infer_attention_score（A5 noquant/fullquant/antiquant/empty + A2A3 数值 key）

A5（arch35，apt.cpp 按 quantMode + emptyTensor 分流）：

| 分支 | TilingKey | 选择条件 | dispatch 模板 | trace |
|---|---|---|---|---|
| empty | bit33=1 (emptyTensor) | actualSeqLenKV==0 或 kv 全空 → emptyTensor=true（empty 优先级高于 quantMode） | fia_empty_regbase（单 Vec 写零） | 设 tiling_impl SetEmptyTensor；读 apt.cpp:47 → fia_arch35_empty.h |
| noquant | QuantMode=31 (bit27-23) | fiaInfo.quantMode==NO_QUANT | fia_noquant_regbase → d==576 走 FAKernelNoquantMla 否则 FlashAttentionNoQuantKernelInfer | 设 tiling_impl.cpp:1393-1395；读 apt.cpp:50 → fia_arch35_noquant.h:70/:99/:114/:125 |
| fullquant (GQA) | QuantMode 17-21,30 | FULL_QUANT；ropeSplit→18/mode7→17/mxfp8→19,20/perToken-head→21；MXFP8 时 sOuter64/sInner512 | fia_fullquant_regbase → FABlockCubeGqaFullquant/FABlockVecInferGqaFullquant | 设 tiling_impl.cpp:1420-1433/370-373；读 apt.cpp:59 → fia_arch35_fullquant.h:58 |
| fullquant (MLA) | 同上 17-21 + MLA path | ropeMode==ROPE_SPLIT | FABlockCubeMlaFullquant/FABlockVecInferMlaFullquant | 读 fia_arch35_fullquant.h:36 |
| antiquant | QuantMode 0/2/6 (bit27-23) | ANTI_QUANT；key/value antiquantMode 组合：antiMode0+valMode1→2 / antiMode2→0(perHead) / antiMode1/3/4/5→6 | fia_antiquant_regbase → FlashAttentionScoreAntiquantKernel（V→C→V 多次跨核 flag） | 设 tiling_impl.cpp:1397-1418；读 apt.cpp:70 → fia_arch35_antiquant.h:75 |

A2A3（arch22，数值 key）：

| 分支 | TilingKey | 选择条件 | dispatch 模板 | trace |
|---|---|---|---|---|
| MLA/nonquant/empty | 105000000xxxxxxxx (FIA_FLAG_TILING=1e17) | REGISTER_TILING_DATA_CLASS 注册；MLA dtype/layout/kvlayout/sparse/FD 编码进 18 位 | FiaKernelNonQuantMla（v3.cpp TILING_KEY_LIST 匹配） | 设 tiling_v3.cpp:32+；读 v3.cpp:96+/:409 INVOKE_FIA_OP_GENERAL_IMPL |
| splitfuse TND | FAI_FLAG_TILING 5e18 系列 (5000/5100/5200 前缀) | TND + causal/swa/no/full mask + learnableSink 变体；FD 变体 51/52 前缀；decoding 5200 | splitfuse kernel (flash_attention_regular(_decode).h) | 设 tilingkey.h:243-396；读 v3.cpp 对应 TILING_KEY_IS |

注：arch38(310P) tiling 分支未 trace；FiaTilingRegistry 注册表内容未逐条 trace；aclnn V1-V5 op_api 差异未 trace。

### quant_flash_attn（A5 MX-FP8 六域 + 编译期派生）

| 分支 | TilingKey | 选择条件 | dispatch 模板 | trace |
|---|---|---|---|---|
| layout BSND/BNSD/TND | InOutLayoutType=0/1/2 | layout_q attr（BSH/BSND→0/BNSD→1/TND→2） | UB 内 S1G(BSH/TND) vs GS1(BNSD) 排布 | 设 qfa_tiling_mxfp8.cpp:166-175；读 quant_flash_attn.cpp:43-44 |
| config D=64/128 | Config=0/1 | sOuterFactor=SOUTER_64 cvRatio=2→sOuter=128，sInner=SINNER_512；D/Dv≤64→0 否则强制 1（else fallback） | S1=128 S2=512 D=64/128 DV=64/128 | 设 qfa_tiling_mxfp8.cpp:122-123/157-164；读 quant_flash_attn.cpp:46-49 |
| quantMode PREFILL | QuantMode=1 | decodeS1GMerge_=false（layout_q_descale≠N2TGD）；useDn=true 合轴 n2*g 当单头 | USE_DN=true → IterateBmm1Dn（MatmulFullMX 256×128） | 设 qfa_tiling_mxfp8.cpp:117/200-204；读 quant_flash_attn.cpp:60 |
| quantMode DECODE | QuantMode=2 | decodeS1GMerge_=true（layout_q_descale==N2TGD）；q_descale 须 5D | useDn=false 不合轴（g 独立）→ IterateBmm1Nd（MatmulFullMX 128×256） | 读 quant_flash_attn.cpp:60；block_cube_mxfp8.h:536/541 |
| hasAttenMask false/true | HasAttenMask | mask_mode==NO_MASK→false 否则 true | CalcCurS2StartEndNoSparse vs WithSparse（BAND/RIGHT_DOWN/TREE 块级裁剪） | 设 qfa_tiling_mxfp8.cpp:195；读 kernel_mxfp8.h:466-489 |
| kvLayout NO_PA/PA_BBH/PA_BNBD/PA_NZ | KvLayoutType=0/1/2/3 | !pageAttentionFlag→0；PA & kvLayout | PAGE_ATTENTION 编译期常量；PA 走 block_table 间接寻址 | 设 qfa_tiling_mxfp8.cpp:177-188；读 quant_flash_attn.cpp:65 |
| IsFd | IsFd=false（恒死代码） | entry isFdConst=false 硬编码（quant_flash_attn.cpp:51）；tiling flashDecodeFlag_ 恒 false | VecFdBlock 编译期裁剪（kernel_mxfp8.h:821-825 if constexpr FLASH_DECODE） | 设 qfa_tiling_mxfp8.cpp:125；读 quant_flash_attn.cpp:51/:95 |

编译期派生：bmm2Write2Ub（GetC2Position dV>256‖s2=256&&s1=64→落 GM）；splitD（dV>256）；L0CBuffSel（M*S2*4B≤L0C/4）；L0BBuffSel（s2=256&&d>128）；PRELOAD_N=2 三级任务预取（kernel_mxfp8.h:590-615）。

注：FA/FD metadata 真实生成路径（split_core_v2::SplitCore）QFA 不调用，metadata 由 aclnn 层 AllocTensor 懒分配，谁填未 trace。

---

## sparse / block-sparse（base 子类）

### block_sparse_attention（A2A3 + A5 FP16/BF16/FP8）

| 分支 | TilingKey | 选择条件 | dispatch 模板 | trace |
|---|---|---|---|---|
| A2A3 TND FP16 NoMask | 9000000030000002 (base 9e16 +0 FP16 +3e7 TND_KV +0 NoCache +0 FloatSM +0 NoMask +2 TND_Q) | A2A3+FP16+TND+NoCache+innerPrecise=0+NoMask+无LSE | BlockSparseAttentionInfer<half,float,NONE,0,0> → BlockSparseAttentionKernel(Membase) | 设 tiling.cpp:1186/1205/1235；读 block_sparse_attention.cpp:46 (#if AICORE==220) |
| A2A3 HALFSM 变体 | +100000 (亿位 innerPrecise=1) | innerPrecise_==1（BF16 禁止） | BlockSparseAttentionInfer<half,half,*,*,*> | 设 tiling.cpp:1220；读 cpp:70-93 |
| A2A3 BF16 变体 | +22220 (位14-15) | BF16（强制 innerPrecise=0） | BlockSparseAttentionInfer<bfloat16_t,float,...> | 设 tiling.cpp:1195/882；读 tilingkey.h:47 |
| A2A3 BNSD 变体 | +5e7 (BNSD_KV) +3 (BNSD_Q) | Q/KV=BNSD | BlockSparseAttentionInfer<*,*,NONE,1,1> | 设 tiling.cpp:1208/1237；读 tilingkey.h:44 |
| LSE 输出变体 | +1e8 (亿位 softmaxLseFlag=1) | softmaxLseFlag=1 → OUT_ONLY 模板参 | BlockSparseAttentionInfer<*,*,OUT_ONLY,*,*> | 设 tiling.cpp:1243 |
| A5 Regular FP16/BF16 | base 9050000000000000 +4e5 innerPrecise=4 + layout/+lse | A5+innerPrecise=4(混合精度)+FP16/BF16+TND/BNSD/BSND±LSE；BSND 仅 A5（tiling.cpp:298） | BsaInferIntfRegular → BsaRegularKernelArch35 (tla/Regbase) | 设 tiling.cpp:1188/1223；读 cpp:131 (#if AICORE==310) /136-202 |
| A5 FullQuant FP8 | base 9.05e17 +10 (FP8+O=FP16) / +20 (O=BF16) + layout | A5+FP8_E4M3FN QKV+O∈{FP16,BF16}+innerPrecise=4 | BsaInferInterfaceFullQuant → BsaFullQuantKernelArch35 | 设 tiling.cpp:1197/1199；读 cpp:204-277；tilingkey.h:86-98 |

### bsa_select_block_mask（仅 layout 维）

| 分支 | TilingKey | 选择条件 | dispatch 模板 | trace |
|---|---|---|---|---|
| BNSD×BNSD | GET_TPL_TILING_KEY(1,1) | q/kv 均为 BNSD（4维） | BSASelectBlockMaskBase<BSALayout::BNSD,BNSD> | 设 tiling_base.cpp:169/432；读 cpp:55 |
| TND×TND | GET_TPL_TILING_KEY(0,0) | q/kv 均为 TND（3维），actualSeqLens 必选 | BSASelectBlockMaskBase<TND,TND> | 设 tiling_base.cpp:175/432；读 cpp:55 |
| 交叉 BNSD×TND / TND×BNSD | GET_TPL_TILING_KEY(1,0)/(0,1) | docs 要求 q/kv 一致但 tiling 不拦（边界场景，未在 example/ut 覆盖） | 交叉 layout 模板实例 | 设 tiling_base.cpp:231；未 trace 实跑组合 |

### sparse_flash_attention（GQA 共享 sparse_indices gather，无 MLA）

| 分支 | TilingKey 字段 | 选择条件 | dispatch 模板 | trace |
|---|---|---|---|---|
| FLASH_DECODE | bit0 | 恒 0（host 写死 0U；splitKVFlag_ 恒 false 无写入点） | FLASH_DECODE 模板参恒 false | 设 sparse_flash_attention_tiling.cpp:285；trace 确认死代码 |
| PAGE_ATTENTION | bit1 | layout_kv=="PA_BSND" | PAGE_ATTENTION 决定 blockTable 绑定 | 设 tiling.cpp:280-282；读 cpp:77/461 |
| LAYOUT_T (Q/out) | bit2 (BSND=0/TND=1) | layout_query attr | SFA_LAYOUT | 设 tiling.cpp:2046-2065/277；读 cpp:86/90/97/100 |
| KV_LAYOUT_T | bit3 (BSND=0/TND=1/PA_BSND=2) | layout_kv attr；非PA 时 kvLayout 必须等于 qLayout | SFA_LAYOUT | 设 tiling.cpp:1924-1956；读 cpp |
| TEMPLATE_MODE | bit4 | s2Size!=0 && sparseBlockSize≤4 → V_TEMPLATE(1)；否则 C_TEMPLATE(0) | SFATemplateMode | 设 tiling.cpp:303-309；读 cpp:96-101(arch22)/85-91(arch35) |
| IS_SPLIT_G | bit5 | gSize>64（N1>128 因 n2 强制=1） | 相邻两 cube 核处理一个 s1 的前/后半 G | 设 tiling.cpp:286；读 arch35 InitCalcParamsEach:198-201 |

### sparse_flash_attention_grad（arch22 32 组合 + arch35 regbase）

| 分支 | TilingKey 字段 | 选择条件 | dispatch 模板 | trace |
|---|---|---|---|---|
| InputDType | bit3-0 | queryType==DT_FLOAT16→0 否则 1 | RegbaseSFAG<half/bfloat16_t> | 设 tiling_bs1_regbase.cpp:187；读 entry_regbase.h:100-112 |
| IsTnd | bit4 | layout==TND→1 否则 0 | IS_TND 模板参 | 设 :188；读 entry_regbase.h:81 |
| GTemplateNum | bit12-5 | 写死 singleM=128（N1 上限） | gTemplateType=128 | 设 :107；template_tiling_key.h:43-44 |
| S2TemplateNum | bit20-13 | 写死 singleN=128=CUBE_BASEN | s2TemplateType=128 | 设 :108；block_cube.h:100 |
| DTemplateNum | bit32-21 | D=512（无 rope）或 576（dq+drope=64） | dTemplateType∈{512,576} | 设 :522；constraint D_SIZE=512/DROPE_SIZE=64 |
| IsRope | bit33 | qRope/kRope 同时非 null（ropeDim 校验=64） | IS_ROPE | 设 :451-468；template_tiling_key.h:49-52 |
| Deterministic | bit34 | GetDeterministic()==1 | IS_DETER → ProcessDeter vs ProcessUnDeter（双 barrier ScatterAddDeter） | 设 :391；读 kernel.h:178-183 |
| arch22 basic 32 组合 | 100000-111111 (6 位 atten/rope/bsnd/det/kvmerge) | GetTilingKey 拼接；KV_MERGE 时 valueIn=key 复用 | SelectedAttentionGradBasic<SFAG_TYPE<...,ATTEN_ENABLE,HAS_ROPE,IS_BSND,IS_DETERMINISTIC,KV_MERGE>> | 设 tiling_bs1_basic.cpp:317-345；读 cpp:79-111 SFAG_DISPATCH_ALL |

### sparse_flash_mla（共享 KV MLA，5 稀疏模式）

| 分支 | TilingKey 字段 | 选择条件 | dispatch 模板 | trace |
|---|---|---|---|---|
| FLASH_DECODE | bit0 | 恒 0（host 写死 0U；FD 由 metadata 驱动非 TilingKey） | SparseFlashMla | 设 tiling.cpp:2136；template_tiling_key.h:35 |
| LAYOUT_T | bit1 (BSND=0/TND=1) | layout_q attr；BSND 强制 cuSeqLensQ 空 | SMLA_LAYOUT | 设 tiling.cpp:2125/534-560；读 swa_kernel.h:100 |
| KV_LAYOUT_T | bit2 (BSND=0/TND=1/PA_BBND=2) | layout_kv attr；非PA 时 q/kv 一致 | pageAttention constexpr | 设 tiling.cpp:2126/562-585；读 swa_kernel.h:97 / csa_kernel.h:100 |
| TEMPLATE_MODE | bit3 (SWA=0/HCA=1/CSA=2/ORI_SPARSE=3/ORI_CMP_SPARSE=4) | 4 输入存在性组合：cmpKv空+cmpSparse空+oriSparse非空→ORI_SPARSE；均空→SWA；cmpKv非空+cmpSparse空→HCA；cmpKv非空+cmpSparse非空+oriSparse空→CSA；全非空→ORI_CMP_SPARSE | CSA/ORI_SPARSE/ORI_CMP_SPARSE→CSA kernel；HCA/SWA→SWA kernel | 设 tiling.cpp:499-532/2136；读 cpp:82-128 |
| SPLIT_G | bit4 (仅 A5) | npuArch==DAV_3510 & gSize>64；A2A3 恒 0 | staging 槽位减半 GetBlockNum()>>1U | 设 tiling.cpp:2133-2134/2136；读 csa_kernel.h:401/421/426 |
| HEAD_RATIO_ONE | bit5 (仅 A2A3) | npuArch==DAV_2201 & perfMode==CSA & gSize==1；A5 恒 0 | arch22 csa_kernel.h:104 HEAD_RATIO_ONE | 设 tiling.cpp:2130-2132；A5 宏无此字段 |

### sparse_flash_mla_grad（反向）

| 分支 | TilingKey | 选择条件 | dispatch 模板 | trace |
|---|---|---|---|---|
| arch22 (DAV_2201) | GET_TPL_TILING_KEY(layout,mode) LAYOUT(4bit)+MODE(4bit) | layout: TND→1 else BSND→0；mode: cmp_sparse_indices→SCFA(2) elif cmp_kv→CFA(1) else SWA(0) | SMLAG_LAYOUT_BSND/TND × SWA/CFA/SCFA_MODE | 设 general.cpp:214-221；REGISTER prio=1 general.cpp:579-580 |
| arch35 (DAV_3510) | GET_TPL_TILING_KEY 10 维位域 InputDType(3)+IsTnd(1)+GTemplate(8)+S2Template(8)+DTemplate(12)+IsOriKVExist(1)+IsCmpKVExist(1)+IsOriKVSparse(1)+IsCmpKVSparse(1)+Deterministic(1) | InputDType: FP16→0/BF16→1；GTemplate=128固定；S2Template=128固定；D=512强制；IsOriKVExist/IsCmpKVExist: ori_kv/cmp_kv optional 是否非空；sparse_indice 存在性 | RegbaseSFAG 12 维 ASCENDC_TPL_ARGS_SEL（fp16/bf16 各 6 组合） | 设 bs1_regbase.cpp:326-363/995-996；读 sparse_flash_mla_grad.cpp:42-50 |

### kv_quant_sparse_flash_attention（量化稀疏 MLA）

| 分支 | TilingKey 字段 | 选择条件 | dispatch 模板 | trace |
|---|---|---|---|---|
| FLASH_DECODE | bit0 | 恒传 0U | ASCENDC_TPL_BOOL_SEL(FLASH_DECODE,0) | 设 tiling.cpp:255-269 |
| PAGE_ATTENTION | bit1 | kvLayout==PA_BSND→1 | PA 模式 block_table 存在 | 设 tiling.cpp:255-269 |
| LAYOUT_T | bit2 (BSND=0/TND=1) | layoutQuery | layoutQuery=static_cast<uint32_t>(qLayout) | 设 tiling.cpp:255-269 |
| KV_LAYOUT_T | bit3 (BSND=0/TND=1/PA_BSND=2) | kvLayout | PA 仅与 BSND/TND Q 组合 | 设 tiling.cpp:255-269；template_tiling_key.h:43-65 |
| TEMPLATE_MODE | bit4 | 恒为 V_TEMPLATE_MODE(1) | InitParams:285 perfMode_ 恒 V_TEMPLATE | 未 trace 是否有 C_TEMPLATE 路径 |
| IS_SPLIT_G | bit5 | gSize>64 | 切 g 轴增并行 | 设 tiling.cpp:255-269 |

### mixed_quant_sparse_flash_mla（量化稀疏 MLA，5 稀疏模式 + 2 量化模式）

| 分支 | TilingKey 字段 | 选择条件 | dispatch 模板 | trace |
|---|---|---|---|---|
| FLASH_DECODE | bit1 | 写死 0U；FD 由 metadata 驱动 ProcessFlashDecode 末段 reduce | bool FLASH_DECODE 恒 false | 设 tiling.cpp:700；读 csa_kernel.h:425-435/666-680 |
| LAYOUT_T | bit2 (BSND=0/TND=1) | layout_q attr | QSMLA_LAYOUT → GetQueryGmFormat: BSND→BSNGD/TND→TNGD | 设 tiling.cpp:697-700；读 csa_block_cube.h:53-61 |
| KV_LAYOUT_T | bit3 (PA_BBND=2/TND=1/BSND=0) | layout_kv attr；isPa=(KV_LAYOUT_T==PA_BBND) | PA 走 blockTable 物理块查表 / TND 走 cuSeqlens / BSND 固定 stride | 设 tiling.cpp:698；读 csa_block_vector.h:324-361 |
| TEMPLATE_MODE | bit4 (SWA=0/HCA=1/CSA=2/ORI_SPARSE=3/ORI_CMP_SPARSE=4) | cmp_kv=null&ori_sparse≠null→ORI_SPARSE；cmp_kv=null&ori_sparse=null→SWA；cmp_kv≠null&cmp_sparse≠null&ori_sparse≠null→ORI_CMP_SPARSE；cmp_kv≠null&cmp_sparse≠null&ori_sparse=null→CSA；cmp_kv≠null&cmp_sparse=null→HCA | 全程同一 CSA kernel 类 MixedQuantSparseFlashMlaCsa，constexpr TEMPLATE_MODE 控制分支与 cmp tiling field | 设 tiling.cpp:612-629；读 csfa_block_vector.h:1030-1043 / csa_kernel.h:225-291 |
| SPLIT_G | bit5 | gSize>64 | vec0→cube KV 传递路径（IS_SPLIT_G? GM v0ResGm : L1 outputL1） | 设 tiling.cpp:648；读 csa_block_cube.h:250-263 |
| QUANT_MODE | bit6 (CONTIGUOUS=1/NONCONTIGUOUS=2) | quantMode attr | CONTIGUOUS→AntiquantVFFp8D448(内嵌 bf16 scale)；NONCONTIGUOUS→AntiquantVFFp8D448_FloatScale(分离 fp32 scale，dCombineBytes=576=rope128+nope448) | 设 tiling.cpp:701；读 csa_block_vector.h:778-787/337-345 |
| KV_DTYPE | bit7 (FP8_E4M3FN=0/HIF8=1) | oriKvType==DT_FLOAT8_E4M3FN→0；否则 HIFLOAT8→1 | fp8_e4m3fn_t / hifloat8_t | 设 tiling.cpp:702；读 cpp:55-67 |

### quant_sparse_flash_mla（量化稀疏 MLA，7 域）

| 分支 | TilingKey 字段 | 选择条件 | dispatch 模板 | trace |
|---|---|---|---|---|
| FLASH_DECODE | bit0 | 恒传 0U（死代码） | ASCENDC_TPL_BOOL_DECL(FLASH_DECODE,0,1) | 设 tiling.cpp:720；quant_sparse_flash_mla.cpp:63 |
| LAYOUT_T | bit (BSND=0/TND=1) | layoutQ attr | s1BaseN2GDv/mm1Ka/attentionOutStride 计算 | 设 tiling.cpp:718；读 cpp:465-480 ComputeConstexpr |
| KV_LAYOUT_T | bit (PA_BBND=2/TND=1/BSND=0) | layoutKv attr；isPa=(==PA_BBND) | PA 走 blockTable 物理页查表 | 设 tiling.cpp:719；读 csa_kernel.h:291 / CopyInKvNotSparse:597 |
| TEMPLATE_MODE | bit (SWA=0/HCA=1/CSA=2/ORI_SPARSE=3/ORI_CMP_SPARSE=4) | 4 输入存在性组合（同 mixed） | ProcessSparseKv/ProcessNotSparseKv；sparse/cmp validS2 算法 | 设 tiling.cpp:604-621/720；读 ProcessVec0:702-713 |
| SPLIT_G | bit | gSize>64 | halfG 切分；totalOffset=v0ResSize*3*(aicIdx>>1) | 设 tiling.cpp:721/288；读 csa_kernel.h:499/646-653 |
| KV_DTYPE | bit | 恒 DTYPE_HIF8(0)；def Q/oriKv 强制 DT_HIFLOAT8 | hifloat8_t 唯一 instantiation | 设 tiling.cpp:721；template_tiling_key.h:45 |
| IS_VEC_S2PHYADDR | bit | TEMPLATE_MODE∈{CSA,ORI_SPARSE,ORI_CMP_SPARSE} & max(cmpUbSize,oriUbSize)≤248KB & blocksize 2 的幂 & kvLayout==PA_BBND | GetKVPhyAddr 预计算物理地址到 workspace；否则 GetRealCmpS2Idx 标量逐行 | 设 tiling.cpp:660-664/721；读 csa_kernel.h:219-228 |

---

## linear / chunked RNN

### chunk_gated_delta_rule（仅 dtype 2 分支）

| 分支 | TilingKey | 选择条件 | dispatch 模板 | trace |
|---|---|---|---|---|
| BF16_STATE | 0UL | stateIsFp32==0（initial_state==BF16，任意 arch） | CGDR<bf16,float,bf16>(arch35 apt.cpp:41) / CGDR<bf16,float>(arch22 .cpp:35) | 设 tiling.cpp:233/360-363 |
| FP32_STATE | 1UL | stateIsFp32==1（initial_state==FLOAT，仅 Ascend950/arch35）；A2A3 被 AnalyzeDtype 拒（"FP32 initial_state only supported on Ascend950"） | CGDR<bf16,float,float>(arch35 apt.cpp:37)；额外 vInnerBf16_/curStateBf16_ workspace 喂 cube，FP32 仅 AIV+state 累加 | 设 tiling.cpp:202-227；arch22 入口 cpp:35 不读 TILING_KEY 永实例化 BF16 |

注：TilingKey 不由 shape 驱动，仅 dtype。真正 shape 分支在运行期固定常量（chunkSize=64 / maxGroupLength=p×aiCoreNum×64 / INVERSE_SHAPE=32 / halfChunkSize=32）。

### recurrent_gated_delta_rule（仅 dtype 2 分支）

| 分支 | TilingKey | 选择条件 | dispatch 模板 | trace |
|---|---|---|---|---|
| BF16_STATE | 0UL | stateDtype_ != DT_FLOAT | RGDR<bf16,bf16,bf16>；CopyInState Cast(stateInUb,stateLocal,CAST_NONE)，CopyOutState Cast CAST_RINT | 设 recurrent_gated_delta_rule_tiling.cpp:118/221-227；读 cpp:36-39 |
| FP32_STATE | 1UL | stateDtype_ == DT_FLOAT | RGDR<bf16,bf16,float>；CopyInState/CopyOutState 直接 DataCopy 无 Cast | 设同上 |

---

## MLA prolog / indexer

### mla_prolog（9 字段 GET_TPL_TILING_KEY）

| 分支 | TilingKey 字段 | 选择条件 | dispatch 模板 | trace |
|---|---|---|---|---|
| CACHE_MODE | bit0-3 | cacheMode 字符串经 CACHE_MODE_HASH_TABLE 映射；TND 重映射为 0(ND) | 编译期模板参 | 设 mla_prolog_tiling.cpp:575-626 |
| SCENARIO | bit4-5 | NO_QUANT=1 否则 2 | MlaPrologVecS1CubS2<MLAPType<...>> | 设 GenTilingKey:579-587；V1 入口 mla_prolog.cpp:55/65/76 仅 dispatch 3 分支 |
| QUANT_MODE | bit6-11 | quantType 量化模式 | MLAPType | 设同上 |
| ENABLE_DEQUANT | bit12 | enableDequantOpt | split_n.h DequantQcAndRopeQc 子分支 | 设 mla_prolog_tiling.cpp:611 |
| ENABLE_GROUP | bit13 | enableGroupComputeOpt（PARTIAL+T==1+Nkv==8+aic≥16+cvRatio!=1） | 8 核 Qc+4 核 Qr 分组双路 | 设 tiling.cpp:436-441；split_n.h:291-304/1069-1086 |
| EMPTY_TENSOR | bit14-15 | EMPTY_QUERY 短路全 0 | 早退 | 设 tiling.cpp:606 |
| ACTUAL_SEQ | bit16-17 | actualSeqMode | 变长寻址 | 设同上 |
| SPLIT_M | bit18-19 | splitMFlag（未在 V1 入口 dispatch） | MlaPrologVecS1CubS2(split_n) | 未 trace V1 是否触发 split_m |
| CV_MODE | bit20-25 | aivNum==aicNum→1:1(ASCENDC_TPL_MIX_AIC_1_1) 否则 1:2 | MIX_AIC_1_1/1_2 | 设 GenTilingKey |

kernel 内 DequantQcAndRopeQc 5 路 if constexpr（group/dequant/full-quant/fp8+e8m0/noop rope）由 split_n.h:2174-2224 驱动。

### lightning_indexer（7 字段 GET_TPL_TILING_KEY）

| 分支 | TilingKey 字段 | 选择条件 | dispatch 模板 | trace |
|---|---|---|---|---|
| DT_Q / DT_K | compile-time | FP16/BF16（def DataType {BF16,FP16}） | half / bfloat16_t | 设 lightning_indexer_tiling.cpp:1105-1106；读 cpp:50-56 |
| DT_OUT | compile-time | 固定 INT32（def.cpp:55） | int32_t | 同上 |
| PAGE_ATTENTION | bool | layout_key=="PA_BSND"（仅与 TND/BSND Q 组合） | LI_LAYOUT_PA_BSND=2 | 设 tiling.cpp:1104；template_tiling_key.h:45-58 |
| LAYOUT_T | 4bit (BSND=0/TND=1) | layout_query；非PA 强制 Q-layout==K-layout | LI_LAYOUT | 设 template_tiling_key.h:26-28/60-86 |
| K_LAYOUT_T | 4bit | layout_key；PA: K=PA_BSND only | LI_LAYOUT | 同上 |
| DT_W_FLAG | bool | weightsType==DT_FLOAT→1（fp32 W），else 0 | LightningIndexerTypeTraits 选 W_T | 设 tiling.cpp:1104；kernel.h:73-74 |

### lightning_indexer_v2（6 字段 × 6 块）

| 分支 | TilingKey | 选择条件 | dispatch 模板 | trace |
|---|---|---|---|---|
| FP16+PA+K=PA_BBND | GET_TPL_TILING_KEY(FP16,FP16,INT32,PA=1,Q∈{BSND,TND},PA_BBND,W_FLAG) | ORIG_DTYPE_Q==FP16 & layout_k=='PA_BBND' | LightningIndexerV2Kernel<half,...>（KeyNd2NzForPA） | 设 template_tiling_key.h:46-51；读 cpp:54-56 |
| BF16+PA+K=PA_BBND | 同上 BF16 | ORIG_DTYPE_Q==BF16 | LightningIndexerV2Kernel<bfloat16_t,...> | 设 :53-58；读 cpp:51-53 |
| FP16/BF16 + PA=0 + Q=BSND + K=BSND | GET_TPL_TILING_KEY(...,PA=0,BSND,BSND) | layout_k=='BSND'（非PA 强制 layout_q==layout_k） | LightningIndexerV2Kernel<*,0,BSND,BSND>（defaultSeqLen*cmpRatio） | 设 :60-65/74-79；读 cpp |
| FP16/BF16 + PA=0 + Q=TND + K=TND | GET_TPL_TILING_KEY(...,PA=0,TND,TND) | layout_k=='TND' | LightningIndexerV2Kernel<*,0,TND,TND>（cuSeqlens 累加） | 设 :67-72/81-86；读 cpp |
| arch dispatch | （编译期） | ascend950→arch35(DAV_3510)；910b/910_93→arch22(DAV_2201) | include arch35/arch22 kernel | 设 cpp:19-23 #if AICORE==310 |

### quant_lightning_indexer（A5 FP8/HIF8/INT8 + A2A3 INT8）

| 分支 | TilingKey | 选择条件 | dispatch 模板 | trace |
|---|---|---|---|---|
| A5 FP8 PA | GET_TPL_TILING_KEY(36,36,3,1,Q∈{BSND,TND},PA_BSND) | arch35+FP8+PA | QuantLightningIndexerKernel<fp8_e4m3fn_t,...,half/uint16_t 或 bf16/uint16_t> | 设 tiling_template_tiling_key.h:36-43；读 cpp:52-55 |
| A5 FP8 连续 | (36,36,3,0,0,0)/(1,1) | arch35+FP8+非PA | 同上 | 设 :52-59 |
| A5 HIFLOAT8 PA | (34,34,3,1,0|1,2) | arch35+HIFLOAT8+PA；强制 sparseCount=2048；只允许 BF16 W+FP32 scale | QuantLightningIndexerKernel<hifloat8,...,bfloat16_t,float32,float32,uint16_t> | 设 :61-64；读 cpp:61-64 |
| A5 HIFLOAT8 连续/TND | (34,34,3,0,0,0)/(1,1) | arch35+HIFLOAT8 | 同上 | 设 :65-72 |
| A5 INT8 PA | (2,2,3,1,0|1,2) | arch35+INT8+PA；只允许 FP16 W/scale | QuantLightningIndexerKernel<int8_t,...,half,half,int32_t,uint32_t>（scoreType=uint32_t 非 uint16） | 设 :73-76；读 cpp:66-68 |
| A5 INT8 连续/TND | (2,2,3,0,0,0)/(1,1) | arch35+INT8 | 同上 | 设 :77-84 |
| A2A3 INT8 PA | (2,2,3,1,0|1,2) | arch22+INT8+PA；910B 只支持 INT8，FP16 W/scale 写死 | QLIPreload<int8_t,...,PAGE_ATTENTION,layout,layout>（不带 weight/scale 模板参） | 设 :96-100；读 cpp:71-72 |
| A2A3 INT8 连续/TND | (2,2,3,0,0,0)/(1,1) | arch22+INT8 | QLIPreload<int8_t,...> | 设 :101-108 |

### quant_lightning_indexer_v2（A5 quantMode 5 模式）

| 分支 | TilingKey | 选择条件 | dispatch 模板 | trace |
|---|---|---|---|---|
| A2A3 INT8 | GET_TPL_TILING_KEY(2,2,3,PA,Q,K) 三组合 | arch22 固定 INT8 不分 quantMode | QLIV2Preload<int8_t,...>（写死 half） | 设 tiling.cpp:1494-1502；读 cpp:75 |
| A5 FP8 (quantMode=1) | 同上 FP8 | quantMode==1 inputQType=DT_FLOAT8_E4M3FN | QLIV2Preload<fp8_e4m3fn_t,...,float,float,float> | 读 cpp:56 |
| A5 MXFP8 (quantMode=3) | 同上 | quantMode==3 scale=DT_FLOAT8_E8M0；IS_MX=true | QLIV2Preload<fp8_e4m3fn_t,...,fp8_e8m0_t,float,float>（LoadData2DMx） | 读 cpp:59 |
| A5 HIFLOAT8 (quantMode=4) | 同上 | quantMode==4 scale=标量 | QLIV2Preload<hifloat8,...,float,float,float>（per-tensor BatchMulWeightAndReduceSumPerTensor） | 读 cpp:62 |
| A5 MXFP4 (quantMode=5) | 同上 | quantMode==5 inputQType=DT_FLOAT4_E2M1 scale=DT_FLOAT8_E8M0 | QLIV2Preload<fp4x2_e2m1_t,...,bfloat16_t,...,fp8_e8m0_t,float,float>（IS_MXFP4，headDim/2 寻址） | 读 cpp:65 |
| A5 INT8 (quantMode=2) | 同上 | quantMode==2 scale=DT_FLOAT16 weights=DT_FLOAT16 | QLIV2Preload<int8_t,...,int32_t,...,half,half,int32_t>（CL0_T=int32） | 读 cpp:69 |

### dense_lightning_indexer_softmax_lse / dense_lightning_indexer_(grad_)kl_loss / sparse_lightning_indexer_(grad_)kl_loss

| 分支 | TilingKey | 选择条件 | dispatch 模板 | trace |
|---|---|---|---|---|
| dense_softmax_lse BSND/TND | GET_TPL_TILING_KEY(0/1) | layout attr BSND/TND | DenseLISoftmaxLse<DenseLISoftmaxLseType<...,LAYOUT::BSND/TND>> | 设 tiling.cpp:624-626；读 dense_..._lse.cpp:42 |
| dense_grad_kl_loss HASROPE | GET_TPL_TILING_KEY(hasRope,layoutQT,layoutKT=layoutQT,SPARSE=3,deter) 五维 | query_rope/key_rope 同存或同缺（tiling.cpp:122-129 强制） | DenseLightningIndexerGradKLLossBase<...,HasRope,Deterministic> | 设 tiling_key.h:33 / tiling.cpp:131/990；读 kernel.cpp:64 → base.h:162 |
| dense_grad_kl_loss SPARSE_MODE | 恒 MQA_SPARSE=3 | sparseMode attr==3 唯一支持 | DLISparseMode::RightDown（kernel.cpp:64 硬编码不读模板参） | 设 tiling_key.h:36；GetS2SparseLen:454-455 |
| dense_grad_kl_loss DETERMINISTIC | bool | GetDeterministic()==1 | true→ComputeMm34Deter+per-AIC 私有 dKeyIndexDeterGm+SyncAll；false→ComputeMm34+atomic add | 设 tiling.cpp:74；读 base.h:653-687 |
| dense_kl_loss_grad | GET_TPL_TILING_KEY(topKRange=0,layoutQ=KT,sparse∈{0,3},6 has*,deter) | topKRange 硬编码 RANGE_0_2K（dense 无 top-k） | DenseLightningIndexerKLLossGradTilingGeneralRegbase（唯一模板 prio=1） | 设 general_regbase.cpp:900-912/941；读 cpp:47-54 |
| sparse_grad_kl_loss arch22 | GET_TPL_TILING_KEY(HASROPE,TOPK_RANGE 8档,LAYOUT_QT=KT,SPARSE=3,DETERMINISTIC) | DAV_2201；TOPK_RANGE 取 kSize∈{1024,2048,3072,4096,5120,6144,7168,8192} | SparseLightningIndexerGradKLLossTilingBase（Membase，prio=10） | 设 general.cpp:959-963；template_tiling_key.h:44-51 |
| sparse_grad_kl_loss arch35 | GET_TPL_TILING_KEY(HASROPE,TOPK_RANGE 2档,LAYOUT_QT=KT,SPARSE=3,DETERMINISTIC) | DAV_3510；kSize≤2048→RANGE_0_2K 否则 RANGE_2K_8K | SparseLightningIndexerGradKLLossTilingBaseRegbase（prio=1） | 设 regbase.cpp:1072-1076；template_tiling_key_regbase.h:37-44 |
| sparse_kl_loss_grad arch22 | HASROPE(false 固定)+TOPK_RANGE(14b)+LAYOUT_Q(4b)+LAYOUT_KT(4b)+SPARSE(4b,0/3)+DETERMINISTIC(1b) | kSize 须==512 或 %1024==0 且 ≤8192；topkSize=(TopKRange)kSize | kernel.cpp:60 SparseLightningIndexerKLLossGradBase<TopKRange,...> | 设 tiling_general.cpp:242-245/379-386；template_tiling_key.h:46-53 |
| sparse_kl_loss_grad arch35 | TOPK_RANGE(4b 2档)+LAYOUT_Q=KT 强制一致+SPARSE(0/3)+5 optional bool+DETERMINISTIC | kSize 1~2048；layoutQuery==layoutKey 强制（仅注册 (0,0)/(1,1)） | SparseLightningIndexerKLLossGradKernelBase（ProcessDeter/ProcessNormal） | 设 tiling_general_regbase.cpp:1073-1076/263/268-282；template_tiling_key_regbase.h:29-40/44-71 |

---

## SP / ring 合并（logsumexp 归并，无 matmul）

### attention_update（A2A3 dtype + A5 updateType）

| 分支 | TilingKey | 选择条件 | dispatch 模板 | trace |
|---|---|---|---|---|
| GO FP32 (A2A3) | 10010 | is_ascendc=false & go=DT_FLOAT | DecodeUpdate<float,float> | 设 decode_update_tiling.cpp:48-49/58/76；读 attention_update.cpp:26 |
| GO FP16 (A2A3) | 10020 | is_ascendc=false & go=DT_FLOAT16 | DecodeUpdate<float,half>（DataCopyPad+Cast CAST_NONE） | 设 :50-51；读 decode_update.h:237-244 |
| GO BF16 (A2A3) | 10030 | is_ascendc=false & go=DT_BF16 | DecodeUpdate<float,bfloat16_t>（CopyOut CAST_RINT） | 设 :52-53；读 decode_update.h:448-453 |
| EMPTY | 10000 | is_ascendc=true(A5) & bshSize==0 | apt entry:31 直接 return | 设 attention_update_tiling.cpp:340-341 |
| WithoutLse (A5) | 20000 | is_ascendc=true & updateType=0（不输出 lse_m） | AttentionUpdateWithoutLse<DTYPE_GO>（无 CopyLseMaxToGm） | 设 :343；读 attention_update_apt.cpp:33 → without_lse_regbase.h:23 |
| WithLse (A5) | 20001 | is_ascendc=true & updateType=1（输出 lse_m） | AttentionUpdateWithLse<DTYPE_GO>（多 outLseMaxQueue_+CopyLseMaxToGm:247） | 设 :343；读 _apt.cpp:37 → with_lse_regbase.h:23 |

### ring_attention_update（A2A3 SBH/TND × dtype + A5 regbase）

| 分支 | TilingKey | 选择条件 | dispatch 模板 | trace |
|---|---|---|---|---|
| A2A3 SBH FP16 | 0 | 非 Regbase & input_layout!='TND' & FP16 | KernelRingAttentionUpdate<half> | 设 tiling.cpp:693/705；读 cpp:33 |
| A2A3 SBH BF16 | 1 | 非 Regbase & 非 TND & BF16（Kirin 3003/3113 排除） | KernelRingAttentionUpdate<bfloat16_t> | 设 :695；读 cpp:42(#if 守卫) |
| A2A3 SBH FP32 | 2 | 非 Regbase & 非 TND & FP32 | KernelRingAttentionUpdate<float> | 设 :697；读 cpp:51 |
| A2A3 TND FP16 | 10 | 非 Regbase & TND & FP16 | KernelRingAttentionUpdateTND<half> | 设 :640/705；读 cpp:59 |
| A2A3 TND BF16 | 11 | TND & BF16 | KernelRingAttentionUpdateTND<bfloat16_t> | 读 cpp:68 |
| A2A3 TND FP32 | 12 | TND & FP32 | KernelRingAttentionUpdateTND<float> | 读 cpp:77 |
| A5 SBH | 100/101/102 | Regbase & 非 TND；dtype 由编译期 DTYPE_PREV_ATTN_OUT 单实例化 | KernelRingAttentionUpdateRegbaseSBH | 设 arch35.cpp:1018/1049/1062；读 _apt.cpp:35 |
| A5 SoftmaxTND | 110/111/112 | Regbase & TND & tndSoftmaxLayout==1 | KernelRingAttentionUpdateRegbaseSoftmaxTND（T*N 合轴分核） | 设 arch35.cpp:1035/1040/1041；读 _apt.cpp:44 |
| A5 TND | 120/121/122 | Regbase & TND & tndSoftmaxLayout!=1 | KernelRingAttentionUpdateRegbaseTND（T 维分核，ND 小则核内多 Seq 全载） | 设 arch35.cpp:1044/1045；读 _apt.cpp:53 |

---

## KV cache gather / scatter / quant（间接寻址搬运）

### gather_pa_kv_cache（A2A3 ND/NZ × dtype + A5 ND/NZ × cumsum × seqOffset）

| 分支 | TilingKey | 选择条件 | dispatch 模板 | trace |
|---|---|---|---|---|
| A2A3 ND int8 | 618 (TILING_KEY_ND=617 + typeByte 1) | 非 A5 & cacheMode=='Norm' & dtype=int8 | GatherPaKvCacheNd<int8_t> | 设 tiling.cpp:32/106-112；读 cpp:29-34 |
| A2A3 ND fp16/bf16 | 619 (617 + typeByte 2) | 非 A5 & Norm & dtype∈{fp16,bf16} | GatherPaKvCacheNd<half> | 设 :112；读 cpp:35-40 |
| A2A3 NZ | 577 (固定，与 dtype 无关) | 非 A5 & cacheMode=='PA_NZ'（NZ 仅 int8） | GatherPaKvCacheNz<int8_t> | 设 :32/101-105；读 cpp:42-46 |
| A5 ND cumsum=true seqOffset=有 | 1111 | A5 & Norm & cumsum=true & seq_offset 存在 | GatherPaKvCacheNd<uint8_t,INDEX,true,true> | 设 arch35_tiling:675-681/97；读 apt.cpp:54 |
| A5 ND cumsum=true seqOffset=无 | 1110 | A5 & Norm & cumsum=true & seq_offset==nullptr | GatherPaKvCacheNd<uint8_t,INDEX,true,false> | 读 apt.cpp:55 |
| A5 ND cumsum=false seqOffset=有 | 1101 | A5 & Norm & cumsum=false & seq_offset 存在 | GatherPaKvCacheNd<uint8_t,INDEX,false,true> | 读 apt.cpp:56 |
| A5 ND cumsum=false seqOffset=无 | 1100 | A5 & Norm & cumsum=false & seq_offset==nullptr | GatherPaKvCacheNd<uint8_t,INDEX,false,false> | 读 apt.cpp:57 |
| A5 NZ cumsum=true seqOffset=有 | 1011 | A5 & PA_NZ & cumsum=true & seq_offset 存在 | GatherPaKvCacheNz<uint8_t,INDEX,true,true> | 读 apt.cpp:58 |
| A5 NZ cumsum=true seqOffset=无 | 1010 | A5 & PA_NZ & cumsum=true & seq_offset==nullptr | GatherPaKvCacheNz<uint8_t,INDEX,true,false> | 读 apt.cpp:59 |
| A5 NZ cumsum=false seqOffset=有 | 1001 | A5 & PA_NZ & cumsum=false & seq_offset 存在 | GatherPaKvCacheNz<uint8_t,INDEX,false,true> | 读 apt.cpp:60 |
| A5 NZ cumsum=false seqOffset=无 | 1000 | A5 & PA_NZ & cumsum=false & seq_offset==nullptr | GatherPaKvCacheNz<uint8_t,INDEX,false,false> | 读 apt.cpp:61 |

### scatter_pa_kv_cache（14 分支，scatter_mode × cache_mode × fully_load × SISO × NCT）

| 分支 | TilingKey | 选择条件 | dispatch 模板 | trace |
|---|---|---|---|---|
| NORMAL_FULLY_LOAD | 1001 | scatter_mode=None/Nct & value_cache非0维 & 单token k+v 能一次入UB | ScatterPaKvCacheNormal::ProcessFullyLoad | 设 tiling.cpp:631-636/515；读 cpp:59 |
| NORMAL_NOT_FULLY_LOAD | 1000 | scatter_mode=None/Nct & 单token k+v 超 UB | ScatterPaKvCacheNormal::Process（head 维切 loop） | 读 cpp:63 |
| NZ_FULLY_LOAD | 2001 | cache_mode=PA_NZ & lastDim 对齐 & 入 UB | ScatterPaKvCacheNormalNzFullyLoad | 读 cpp:69 |
| NZ_NOT_FULLY_LOAD | 2000 | PA_NZ & 超 UB | ScatterPaKvCacheNormalNzNotFullyLoad | 读 cpp:73 |
| ALIBI | 3000 | scatter_mode=Alibi & compress_lens+seq_lens 存在 & 无 compress_seq_offset | ScatterPaKvCacheCompressAlibi | 读 cpp:79；tiling.cpp:515 |
| ROPE | 4000 | scatter_mode=Rope & compress_lens+compress_seq_offset+seq_lens 全存在（仅 FP16/BF16） | ScatterPaKvCacheCompressRope | 读 cpp:87 |
| OMNI | 6000 | scatter_mode=Omni & 三可选输入全存在（仅 FP16/BF16） | ScatterPaKvCacheCompressOmni | 读 cpp:94 |
| NHSD | 9000 | scatter_mode=NHSD & keyCache[num_blocks,num_head,block_size,head_size]（仅 FP16/BF16） | ScatterPaKvCacheNHSD | 读 cpp:99；tiling.cpp:521/590 |
| SISO_FULLY_LOAD | 5001 | value_cache 为 0 维（空）& key 单 token 入 UB | ScatterPaKvCacheNormalSiso::ProcessFullyLoad | 读 cpp:106；tiling.cpp:534-538 |
| SISO_NOT_FULLY_LOAD | 5000 | value_cache 0 维 & 超 UB | ScatterPaKvCacheNormalSiso::Process | 读 cpp:110 |
| NORM_NCT_FULLY_LOAD | 7001 | scatter_mode=Nct & NCT=true 模板 & 入 UB | ScatterPaKvCacheNormal<...,true>::ProcessFullyLoad | 读 cpp:116；tiling.cpp:519 |
| NORM_NCT_NOT_FULLY_LOAD | 7000 | Nct & 超 UB | ScatterPaKvCacheNormal<...,true>::Process | 读 cpp:120 |
| SISO_NCT_FULLY_LOAD | 8001 | Nct & value_cache 0 维 & 入 UB | ScatterPaKvCacheNormalSiso<...,true>::ProcessFullyLoad | 读 cpp:126；tiling.cpp:535 |
| SISO_NCT_NOT_FULLY_LOAD | 8000 | Nct & 0 维 & 超 UB | ScatterPaKvCacheNormalSiso<...,true>::Process | 读 cpp:130 |

注：A2A3 SMALL_TOKEN=1000 阈值（tiling.cpp:632）— numTokens≥1000 且非 NZ 时即便 UB 能装也走 not_fully_load（负优化警惕点，需 msprof 实测）。

### scatter_pa_kv_cache_with_k_scale（FP8，仅 schMode 2 分支）

| 分支 | TilingKey | 选择条件 | dispatch 模板 | trace |
|---|---|---|---|---|
| SCENE_SPECIALIZED | GET_TPL_TILING_KEY(0) / ICPU=1000000 | kHeadSize == vHeadSize（tiling.cpp:521） | simt.h:274 ScatterKvKVVf（同时写 K+V，count=nT*nH*kH） | 设 tiling.cpp:518-527/585；读 apt.cpp:34 → simt.h:282 |
| SCENE_GENERALIZED | GET_TPL_TILING_KEY(1) / ICPU=1000001 | kHeadSize != vHeadSize（tiling.cpp:523） | simt.h:291 LaunchKeyVf+LaunchValueVf（分开搬 K 与 V） | 读 simt.h:301-302 |

### indexer_quant_cache（KV-cache 原地动态量化，6 分支 = quant_mode × rowFactor）

| 分支 | TilingKey | 选择条件 | dispatch 模板 | trace |
|---|---|---|---|---|
| single-row MX-FP8 | 10000 | quant_mode=0 & rowFactor=1 | IndexerQuantCacheSingleRowMxFp8 | 设 tiling.cpp:366-374；读 cpp:68-72 |
| single-row Normal | 10001 | quant_mode=1/2 & rowFactor=1（mode2 HiFloat8 也落此 key） | IndexerQuantCacheSingleRow（按 roundScale 选 VFProcessDynamicBlockQuant true/false；HiFloat8 选 VFProcessHifp8Quant） | 设 :370-371；读 cpp:58-62；single_row.h:79-85 |
| single-row MX-FP4 | 10002 | quant_mode=3 & rowFactor=1 | IndexerQuantCacheSingleRowMxFp4 | 设 :372-373；读 cpp:78-82 |
| multi-row MX-FP8 | 10010 (+10) | quant_mode=0 & rowFactor>1 | IndexerQuantCacheMultiRowMxFp8（copyout 4 展开 FOUR_UNFOLD=4） | 设 :367-368；读 cpp:63-67 |
| multi-row Normal | 10011 | quant_mode=1/2 & rowFactor>1 | IndexerQuantCacheMultiRow（按 quantMode 选 Hifp8/DynamicBlock） | 设 :367-368/370-371；读 cpp:53-57 |
| multi-row MX-FP4 | 10012 | quant_mode=3 & rowFactor>1 | IndexerQuantCacheMultiRowMxFp4（indexBuf 缓存 slot） | 设 :367-368/372-373；读 cpp:73-77 |

---

## Compressor（KV-cache 压缩：GEMM→softmax→加权 ReduceSum）

### compressor（NORMAL / FULL_LOAD / EMPTY × arch）

| 分支 | TilingKey (TEMPLATE_ID bit9-10) | 选择条件 | dispatch 模板 | trace |
|---|---|---|---|---|
| EMPTY_X | 1 | x 的 B/S/T 任一为 0 | blockDim=1，不分配 workspace | 设 compressor_tiling.cpp:268-271/344/313-321；读 cpp:53 |
| NORMAL | 0 | 非空 & 不满足 FULL_LOAD | arch22=CompressorKernelPerf；arch35=CompressorKernel(走 SplitK) | 设 SetTemplateId 默认；SetInnerSplitInfo arch22:231-237/arch35:233-235；读 cpp:66/72 |
| FULL_LOAD | 2 | arch22: BSH & seqSize≤4 & tokenSize≤128；arch35: 950 & BSH & seqSize≤4 & tokenSize≤256 | CompressorKernelFullLoad（loopTimes=1 全量一次驻留） | 设 arch22:180-181/arch35:182-183；读 cpp:63/69 |

### quant_compressor（A5-only，10 域 GET_TPL_TILING_KEY）

| 分支 | TilingKey 字段 | 选择条件 | dispatch 模板 | trace |
|---|---|---|---|---|
| TEMPLATE_ID EMPTY_X | bit10-11=1 | x.dim0/dim1 或 TH dim0==0 | 无 kernel 实例化（直接 return） | 设 tiling.cpp:270-292/344/326；读 quant_compressor.cpp:41-43 |
| TEMPLATE_ID NORMAL | bit10-11=0 | 非 EMPTY 且非 FULL_LOAD | QuantCompressorKernel（mBase=256/dBase=128/coff） | 设 SetTemplateId 默认；读 cpp:55 |
| TEMPLATE_ID FULL_LOAD | bit10-11=2 | 950 & BSH & seqSize≤4 & tokenSize≤256 | QuantCompressorKernelFullLoad（mBase=256/dBase=256/(coff*2) 静态切核） | 设 tiling.cpp:189-194；读 cpp:51-53 |
| X_LAYOUT BSH/TH | bit0 | x.dimNum==3→0(BSH)；==2→1(TH)，batchSize=cuSeqlens.dim0-1 | 编译期 COMPType 模板参；TH 绑 cuSeqlensGm_ | 设 tiling.cpp:49-53/355-359；读 block_cube.h:141-143 |
| X_DTYPE HIFP8 | bit1-4=0 (唯一) | dtype 固定 HIFP8 | X_T=hifloat8_t；cube 原生 MMAD | 设 tiling.cpp:347；读 block_cube.h:47/297-303 |
| QUANT_MODE=1 | bit9 (唯一) | quantMode==1 唯一（A8W8_A_HIFP8_PER_TENSOR_W_HIFP8_PER_CHANNEL） | 强制 descale 必选 → vec Dequant 路径 | 设 tiling.cpp:695-703/742-762 |
| COFF DISABLE/OVERLAP | bit5-6 (1/2) | coff==1→DISABLE(无 overlap)；coff==2→OVERLAP(pre/cur 交错) | Dequant<COFF> 选 Coff1/Coff2 特化 | 设 tiling.cpp:643；读 vf_dequant.h:468-484 |
| CACHE_MODE LINEAR/RING | bit7-8 (1/2) | cacheMode==1(LINEAR stateBlockTable 2维) / 2(RING 强制 blockNum≥batchSize 且 stateBlockTable 1维) | WriteToCacheState 按 blockTable 寻址 | 设 tiling.cpp:804-824/158-168 |

---

## Causal Conv1d（因果卷积 K=3，纯 Vector）

### fused_causal_conv1d（BH/BSH × FP16/BF16）

| 分支 | TilingKey | 选择条件 | dispatch 模板 | trace |
|---|---|---|---|---|
| CutBH BF16 | 20000 (TILING_KEY_BH_BF16) | xDimNum==3 OR (xDimNum==2 AND maxQueryLen≤8) & BF16 | FusedCausalConv1dCutBH<bfloat16_t> | 设 cut_bh_tiling_arch35.cpp:1109；读 fused_causal_conv1d_apt.cpp:48-53 |
| CutBH FP16 | 20001 (TILING_KEY_BH_FP16) | 同上 & FP16 | FusedCausalConv1dCutBH<half> | 设 :1111；读 :55-61 |
| CutBSH BF16 | 10000 (TILING_KEY_BSH_BF16) | xDimNum==2 AND maxQueryLen>8（长序列 prefill/decode） & BF16 | FusedCausalConv1dCutBSH<bfloat16_t> | 设 cut_bsh_tiling_arch35.cpp:962；读 apt.cpp:63-68 |
| CutBSH FP16 | 10001 (TILING_KEY_BSH_FP16) | 同上 & FP16 | FusedCausalConv1dCutBSH<half> | 设 :964；读 :71-76 |

### masked_causal_conv1d / _backward（仅 dtype 2 分支）

| 分支 | TilingKey | 选择条件 | dispatch 模板 | trace |
|---|---|---|---|---|
| masked BF16 | 10000 | xType==DT_BF16 | MaskedCausalConv1d<bfloat16_t> | 设 tiling_arch35.cpp:500-505/:41；读 apt.cpp:33-35 |
| masked FP16 | 10001 | xType==DT_FLOAT16（默认） | MaskedCausalConv1d<half> | 设 :504/:42；读 apt.cpp:40-42 |
| backward BF16 | 10000 | grad_y==DT_BF16 | MaskedCausalConv1dBackward<bfloat16_t> | 设 backward tiling_arch35.cpp:475-481/509；读 apt.cpp:39-42 |
| backward FP16 | 10001 | grad_y==DT_FLOAT16 | MaskedCausalConv1dBackward<half> | 设 :480；读 apt.cpp:43-46 |

---

## Stem OAM（动态稀疏前置评分，纯 SIMD）

### stem_oam_prep_paged_kv / stem_oam_prep_varlen_q

| 分支 | TilingKey | 选择条件 | dispatch 模板 | trace |
|---|---|---|---|---|
| prep_paged_kv 唯一 | 1 (GET_TPL_TILING_KEY(true)) | 恒定；非 Regbase 直接 GRAPH_FAILED | StemOamPrepPagedKvTilingSimd（AIV-only，REGISTER prio=0） | 设 tiling_simd.cpp:306/378；读 apt.cpp:20（body 无 if 分支） |
| prep_varlen_q 唯一 | 0 (DEFAULT_TILING_KEY) | 无条件，所有 shape/dtype 走同一 kernel | StemOamPrepVarlenQ（arch35 regbase __simd_vf__） | 设 tiling.cpp:148/177；读 cpp:18-25（不读 TilingKey，分支由运行时 shape/cuSeqLens 驱动） |

---

## shape→模板 关键阈值汇总（跨 attention 子类）

| 阈值 | 值 | 用途 | trace |
|---|---|---|---|
| FlashDecode BN ratio | 0.4 / 0.5 | BN2 ≤ ratio×核数 才切 SplitKV（NORMAL/CV） | incre check.cpp:1021；fused_infer tiling_impl.cpp:814-845 |
| FlashDecode maxActualseq | 2048 / 256 / 1024 | GQA(G>1) 需 ≥2048 才切；noquant ≥256；PA+910B+非MLA+≤1024 不切 | fused_infer :814-845；incre check.cpp:1001/1043 |
| MLA_THRESHOLD | 256 | headSize>256 → CVDIFF_MLA | prompt_flash_attention tiling.cpp:159/2855 |
| DSPLIT_THRESHOLDS_512 | 512 | hDivN(D)>512 → splitD=1 | prompt_flash_attention tiling.cpp:112/5997-6002 |
| MATMUL_NORM_MIN_SEQ / MIN_HEADSIZE | 128 / 128 | enableMatmulNorm 准入（K 足够长摊销 L1 reuse） | prompt_flash_attention tiling.cpp:6018-6023 |
| seq3K / seq16K | 3072 / 16384 | SPLIT_NBS_CUBE / SPLIT_ONEN_CUBE 长序列阈值 | prompt_flash_attention tiling.cpp:905-940 |
| s2SizeLimitMax/Min | 1024 / 128 | flash_attention_score S1 模板准入（S2≤1024 且 >128） | general.cpp:2832-2836 |
| SAB_TND_SIZE | 1024 | FAG/flash_attn TND SameAB 平均 seq 阈值 | FAG common.cpp:342；flash_attn 经验 |
| SOUTER_64 / SOUTER_32 / SINNER_128 / SINNER_256 / SINNER_512 | 64/32/128/256/512 | FA basic block 对齐档（D/S1/S2 静态化） | flash_attn common_def.h；fused_infer AdjustSinnerAndSouter:344-379；QFA qfa_tiling_mxfp8.cpp:122-123 |
| gSize>64 (IS_SPLIT_G) | 64 | sparse MLA / sparse_flash_attention G 轴切核阈值 | sparse_flash_mla tiling.cpp:2133；sparse_flash_attention tiling.cpp:286 |
| HIGH_PERF_SUPPORT_S2_BASIC | 128 | flash_attention_score B 模板兜底 alignedS2 上限 | general.cpp:57 |
| chunkSize / INVERSE_SHAPE / maxGroupLength=p×aiCoreNum×64 | 64 / 32 / p=2 | chunk_gated_delta_rule 固定常量（论文级，非 shape 驱动） | chunk_gated_delta_rule tiling.cpp:119/62/122；stage1.h:32 |
| SMALL_TOKEN (scatter) | 1000 | scatter_pa_kv_cache A2A3 fully→not-fully 切换（负优化警惕） | scatter_pa_kv_cache_tiling.cpp:632 |
| TopKRange（sparse_lightning arch22） | 1024-8192 (%1024==0 或 ==512) | sparse_lightning_indexer_kl_loss_grad TOPK_RANGE 8 档 | tiling_general.cpp:242-244 |
| INNER_PRECISE | 0/1/4 | flash_attention_score / block_sparse softmax 精度档（A2A3 0/1，A5 4 LOW_HIGH_MIXED） | block_sparse tiling.cpp:882/1223 |
