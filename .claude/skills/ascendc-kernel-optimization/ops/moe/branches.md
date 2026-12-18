# MoE 类 TilingKey 分支总表

跨 13 算子的 TilingKey / dispatch 模板 / 选择条件 / trace。按算子分组。

trace 真源：`ops-transformer_AI/moe/${op}/op_host/op_tiling/` 设 key，`op_kernel/*.cpp` 读 key。

约定：
- `key 设：file:line` 指 host tiling 调 `SetTilingKey` / `GetTilingKey return` / `GET_TPL_TILING_KEY`
- `key 读：file:line` 指 kernel 入口 `TILING_KEY_IS` 或 `ASCENDC_TPL_SEL`
- "未 trace 到" = trace JSON 标 untraced 的项
- A2A3 = arch22（Ascend910B/910_93/910B3/310P），A5 = arch35（Ascend950/DAV_3510）

---

## moe_finalize_routing_v2（MoE finalize 路由：gather + 累加 + scatter）

### A2A3 membase（opFile=moe_finalize_routing_v2，membase.cpp:823-840 级联）

| 分支 | TilingKey | 选择条件 | dispatch 模板 | trace |
|---|---|---|---|---|
| OptimizedCutH | DTYPE_FLOAT_CUTH_NETWORK=20018 / _WITHOUT_BIAS=20019 | h==5120(NETWORKSIZE2_V2) && FP32 && skip1!=null && bias!=null && k%2==0 && dropPadMode==0 且 OptimizedCutH() UB 预算成功 | MoeFinalizeRoutingV2FpCuthK2Optimized<float> | 设 membase.cpp:645,825；读 cpp:117-120 |
| DB_ALL_BIAS | FLOAT=20015 / FLOAT16=20016 / BF16=20017 / BF16 mix=20043 / WITHOUT_BIAS=20034/20035/20036/20049 | k<=256(BOUND_K_V2) 且 LoadBiasAndCalcTiling 成功（UB 装下全 bias+全H+全K） | MoeFinalizeRoutingV2FpDbAllBias<T,ISBIASEXIST> | 设 membase.cpp:667-691,827；读 cpp（fp_db_all_bias.h） |
| BIG_K | FLOAT=20000 / FLOAT16=20001 / BF16=20002 / mix=20038 / WITHOUT_BIAS=20019-20021,20044 | k>256 且非上面分支 | MoeFinalizeRoutingV2FpCutK / Bf16CutK（normalK_=256） | 设 membase.cpp:693-717,829；读 cpp:93-96 |
| DB（H+K 全载） | FLOAT=20004 / FLOAT16=20005 / BF16=20003 / mix=20039 / WITHOUT_BIAS=20023/20024/20022/20045 | isCanLoadH_=true（LoadHKAndCalcTiling 成功，H 与 K 都整载 UB） | MoeFinalizeRoutingV2FpDb / BF16 | 设 membase.cpp:719-743,831；读 cpp:97-100/153-156/205-208 |
| CUTH_K2 | FLOAT=20006 / FLOAT16=20007 / BF16=20008 / mix=20040 / WITHOUT_BIAS=20025-20027/20046 | isCanLoadH_=false && k_==2(UNROLL_TIMES_WITH_K2_V2) | MoeFinalizeRoutingV2FpCuthK2 / Bf16CuthK2 | 设 membase.cpp:745-769,833；读 cpp:101-104 |
| CUTH_K4 | FLOAT=20009 / FLOAT16=20010 / BF16=20011 / mix=20041 / WITHOUT_BIAS=20028-20030/20047 | isCanLoadH_=false && k_==4 | MoeFinalizeRoutingV2FpCuthK4 / Bf16CuthK4 | 设 membase.cpp:771-795,835；读 cpp:105-108 |
| CUTH default | FLOAT=20012 / FLOAT16=20013 / BF16=20014 / mix=20042 / WITHOUT_BIAS=20031-20033/20048 | isCanLoadH_=false && k!=2 && k!=4 | MoeFinalizeRoutingV2FpCuth / Bf16Cuth | 设 membase.cpp:797-821,837；读 cpp:109-112 |

### A5 regbase（opFile=moe_finalize_routing_v2_apt，arch35.cpp:1007-1032 组合 key）

4 load 粒度 × 4 dropPadMode × 3 scaleDtype = 48 keys。

| 分支 | TilingKey base | 选择条件 | dispatch 模板 | trace |
|---|---|---|---|---|
| ROW_K_H FULL_LOAD | 30000 (+mode 0/10/20/30 +scale 0/1/2) | IsRowKHFullLoad（row×K×H 全 UB 装下） | MoeFinalizeRoutingV2RowKHFullLoad<T,S,dropPadMode> | 设 arch35.cpp:1010；读 apt.cpp:189-224 |
| K_H FULL_LOAD | 40000 | IsKHFullLoad（K-H 全载，row 分块）；k<=4 走 CalcRowFactorForKHFullLoad | MoeFinalizeRoutingV2KHFullLoad（K1/K4 特化） | 设 arch35.cpp:1011；读 apt.cpp:225-261 |
| H FULL_LOAD | 10000 | IsHFullLoad（仅 H 全载，K 切块） | MoeFinalizeRoutingV2HFullLoad<T,S,dropPadMode> | 设 arch35.cpp:1013；读 apt.cpp:117-152 |
| SPLIT_H / H_PARTIAL | 20000 | 三级 full load 都 false（兜底，H 也切） | MoeFinalizeRoutingV2HPartialLoad<T,S,dropPadMode> | 设 arch35.cpp:1016；读 apt.cpp:153-188 |

---

## moe_finalize_routing_v2_grad（finalize 反向 scatter + reduce）

| 分支 | TilingKey | arch | 选择条件 | dispatch 模板 | trace |
|---|---|---|---|---|---|
| WITHOUT_SCALE_NOT_CUT_H | 10001 | A2A3+A5 | scales 空 && hidden<=hiddenPrePart | MoeFinalizeRoutingV2GradWithoutScaleNotCutH（纯 scatter-copy，无 Compute） | 设 membase_tiling:57/59；arch35 without_scale_tiling:65；读 cpp:36 / apt.cpp:39 |
| WITHOUT_SCALE_CUT_H | 10002 | A2A3+A5 | scales 空 && hidden>hiddenPrePart | MoeFinalizeRoutingV2GradWithoutScaleCutH | 设 membase_tiling:75/63；arch35 without_scale_tiling:79-85；读 cpp:40 / apt.cpp |
| WITH_SCALE_NOT_CUT_H | 20001 | A2A3 only | scales 存在 && hidden<=hiddenPrePart（升 FP32 算） | MoeFinalizeRoutingV2GradWithScaleNotCutH | 设 membase_tiling:83-101,102；读 cpp:44 |
| WITH_SCALE_CUT_H | 20002 | A2A3 only | scales 存在 && hidden>hiddenPrePart | MoeFinalizeRoutingV2GradWithScaleCutH | 设 membase_tiling:104；读 cpp:50 |
| WITH_SCALE_NOT_CUT_H_WITHOUT_BIAS | 20011 | A5 only | regbase + scales + bias 空 + hidden<=prePart | MoeFinalizeRoutingV2GradRegbaseNotCutH<IsBiasExist=false> | 设 not_split_h_tiling_arch35:79-80；读 apt.cpp:61 |
| WITH_SCALE_NOT_CUT_H_WITH_BIAS | 20021 | A5 only | regbase + scales + bias 存在 | 同上 IsBiasExist=true | 设同上；读 apt.cpp（IsBiasExist 模板特化） |
| WITH_SCALE_CUT_H_WITHOUT_BIAS | 20012 | A5 only | regbase + scales + bias 空 + hidden>prePart | MoeFinalizeRoutingV2GradRegBaseCutH<IsBiasExist=false>（三级 cache 折叠） | 设 split_h_tiling_arch35:132-150；读 apt.cpp:81 |
| WITH_SCALE_CUT_H_WITH_BIAS | 20022 | A5 only | regbase + scales + bias 存在 + hidden>prePart | 同上 IsBiasExist=true | 设同上；读 apt.cpp |

注：membase path prio=10000（唯一模板），arch35 path 按 prio 升序 2000(without_scale)→3000(NotSplitH)→4000(SplitH) 试 IsCapable。

---

## moe_gating_top_k（逐行门控选专家：norm + 分组 TopK + hash 查表）

### A2A3（tiling.cpp:580-608）

| 分支 | TilingKey | 选择条件 | dispatch 模板 | trace |
|---|---|---|---|---|
| DeepSeekV3 高性能对齐 | 0 (EKFullload) | expertCount==256 && groupCount==8 && kGroup==4 && k<=32 && addBias && groupSelectMode==1(SUM) && renorm==0 && normType==1(SIGMOID) && !outFlag | MoeGatingTopKEKFullload<DTYPE_X> | 设 tiling.cpp:580-587；读 cpp:50 |
| 不分组（无 hash） | 1 (WithoutGroup) | (groupCount==1 \|\| groupCount==expertCount \|\| kGroup==groupCount) && hashFlag==0 | MoeGatingTopKWithoutGroup<DTYPE_X,int32_t,int32_t> | 设 tiling.cpp:596；读 cpp:54 |
| 通用分组 | 2 (Generalized) | 默认 else（groupCount>1 && kGroup<groupCount） | MoeGatingTopKGenerlized<DTYPE_X> | 设 tiling.cpp:607；读 cpp:58 |
| hash 不分组（INT32,INT64） | 3 | 不分组条件 && hashFlag && inputIdsDtype==INT32 && tid2eidDtype==INT64 | MoeGatingTopKWithoutGroup<DTYPE_X,int32_t,int64_t> | 设 tiling.cpp:598；读 cpp:62 |
| hash 不分组（INT32,INT32） | 4 | 同上 INT32/INT32 | <DTYPE_X,int32_t,int32_t> | 设 tiling.cpp:600；读 cpp:66 |
| hash 不分组（INT64,INT64） | 5 | 同上 INT64/INT64 | <DTYPE_X,int64_t,int64_t> | 设 tiling.cpp:602；读 cpp:70 |
| hash 不分组（INT64,INT32） | 6 | 同上 else | <DTYPE_X,int64_t,int32_t> | 设 tiling.cpp:604；读 cpp:74 |

### A5（arch35 tiling:697-713，prio 1000）

| 分支 | TilingKey | 选择条件 | dispatch 模板 | trace |
|---|---|---|---|---|
| Regbase 通用（含 softplus normType=2） | 10000 | Regbase SoC && hashFlag==false（isSimplifiedPath 时强制 kGroup=groupCount=1） | MoeGatingTopKRegbase<DTYPE_X,int32_t,int32_t> | 设 arch35 tiling:697；读 apt.cpp:47 |
| hash（INT32,INT64） | 10001 | Regbase && hashFlag && inputIdsDtype==INT32 && tid2eidDtype!=INT32 | <DTYPE_X,int32_t,int64_t> | 设 arch35 tiling:707；读 apt.cpp:51 |
| hash（INT32,INT32） | 10002 | 同上 INT32/INT32 | <DTYPE_X,int32_t,int32_t> | 设 arch35 tiling:709；读 apt.cpp:47 |
| hash（INT64,INT64） | 10003 | 同上 INT64/INT64 | <DTYPE_X,int64_t,int64_t> | 设 arch35 tiling:711；读 apt.cpp:55 |
| hash（INT64,INT32） | 10004 | 同上 else | <DTYPE_X,int64_t,int32_t> | 设 arch35 tiling:713；读 apt.cpp:59 |

注：A5 单 Regbase kernel 内运行时再四态分发（isSimplifiedPath / k_<=VL_FLOAT_SIZE(64) / expertIdxPad / needNorm）。

---

## moe_gating_top_k_softmax（softmax + topk，A2A3/A5/310P 三 arch）

host prio 升序：Regbase(100) < 310P(200) < Perf(1000) < EKFullLoad(10000) < KFullLoad(20000)。

| 分支 | TilingKey | arch | 选择条件 | dispatch 模板 | trace |
|---|---|---|---|---|---|
| Regbase 无finished 无pad | 100000 | A5 | IsRegbaseSocVersion + hasFinished=false + expertCount%32==0 | MoeGatingTopKSoftmaxFullloadGenerlized<T,false,false> | 设 tiling_arch35.cpp:143；读 apt.cpp:43 |
| Regbase 有finished 无pad | 100001 | A5 | + hasFinished=true | <T,true,false> | 设 tiling_arch35.cpp:146；读 apt.cpp:47 |
| Regbase 无finished 需pad | 100010 | A5 | + padNegInfCount>0(expertCount 非 32 整除) | <T,false,true> | 设 tiling_arch35.cpp:149；读 apt.cpp:51 |
| Regbase 有finished 需pad | 100011 | A5 | + 两者 | <T,true,true> | 设 tiling_arch35.cpp:146-151；读 apt.cpp:55 |
| 310P FP16 | 18 | 310P | SocVersion==ASCEND310P + FP16 + col%16==0 | MoeGatingTopKSoftmax310P<half,int32_t> | 设 tiling_310p.cpp:160-169；读 cpp:32（kernel.cpp:17 `__NPU_ARCH__==2002` 编译期分支） |
| E_K_FULL_LOAD 单/双缓冲 | 0/1/2/3/4/5 | A2A3 | col<=MAX_COL_IN_UB(98304) 且一行 E 进 UB（单缓冲）；进 UB/2 则双缓冲（key+1） | MoeGatingTopKSoftmaxEKFullLoad<T,BUFFER_NUM(1或2)>（SoftMax+TopK 高阶 API） | 设 tiling_e_k_full_load.cpp:167-180；读 cpp:89-105 |
| PERF | 9-17 | A2A3 | (col<=1024 && col%8==0 && k<=8) \|\| col<8（colRange: <=8/<=64/>64） | MoeGatingTopKSoftmaxPerf<T,ColRangeEnum>（手写 SoftmaxFP32Perf+Sort32+MrgSort4） | 设 tiling_perf.cpp:160-197；读 cpp:116-142 |
| K_FULL_LOAD 兜底 | 6/7/8 | A2A3 | IsCapable 恒 true（col>1024 或 E 进不了 UB 时） | MoeGatingTopKSoftmaxKFullLoad<T,2>（SoftmaxFlashV2 增量） | 设 tiling_k_full_load.cpp:204-217；读 cpp:107-115 |

---

## moe_gating_top_k_softmax_v2（renorm=0: softmax→topK；renorm=1: topK→softmax）

key = `100000 + scene*1000 + renorm*100 + dtype*10 + lastDigit`（tiling.h:170-201）。host prio：A5 PerfRegbase(999) < A2A3 Perf(1000) < EKFullLoad(10000) < KFullLoad(20000)/KRenorm(20001)。

| 分支 | TilingKey 模式 | arch | 选择条件 | dispatch 模板 | trace |
|---|---|---|---|---|---|
| EKFullLoad scene=1 | 1010X0/1010X1 | A2A3+A5 | col<=8160(MAX_COL_IN_UB) 且单行+topk/softmax 临时区塞进 UB | MoeGatingTopKSoftmaxV2EKFullLoad<T,bufferNum,renorm> | 设 tiling_ek_fullload.cpp:149-155；读 cpp:68-103 / apt.cpp:67-102 |
| KFullLoad scene=2 (renorm=0) | 102011/102021/102031 | A2A3+A5 | renorm==0 且 Perf/EK 都 IsCapable=false（列大） | MoeGatingTopKSoftmaxV2KFullLoad<T,0>（SoftmaxFlashV2） | 设 tiling_k_fullload.cpp:185-192；读 cpp:104-112 |
| KRenorm scene=2 (renorm=1) | 102111/102121/102131 | A2A3+A5 | renorm==1 且 Perf/EK IsCapable=false（按 K 轴切更省 UB） | MoeGatingTopKSoftmaxV2KRenorm<T,1> | 设 tiling_k_renorm.cpp:179-186；读 cpp:113-121 |
| PERF scene=3 (A2A3) | 1030X1/1030X2/1030X3 (末位=colRange) | A2A3 only | 非 regbase 且 ((col<=1024 && col%8==0 && k<=8) \|\| col<8) | MoeGatingTopKSoftmaxV2Perf<T,renorm,ColRangeEnum> | 设 tiling_perf.cpp:145-152；读 cpp:122-176 |
| PERF scene=3 (A5) | 1030X0 (末位=0) | A5 only | regbase + 同 col/k 约束 | arch35/MoeGatingTopKSoftmaxV2Perf<T,renorm>（MicroAPI 重写 topK/extract/update） | 设 regbase_tiling_perf.cpp:134-140；读 apt.cpp:103-115 |

---

## moe_init_routing（sort + srcToDst + gather 三段，A2A3/A5 双轨）

| 分支 | TilingKey | 选择条件 | dispatch 模板 | trace |
|---|---|---|---|---|
| FullLoad 单核全载融合 | 0 | cols<=16376(MAX_COLS_ONE_LOOP) 且 UB 装得下 sort+gather（IsFullLoad tiling.cpp:661-691） | MoeFullLoad（单核 CopyIn→SortCompute→CopyOutIdx→CopyOutX，其余核并行 gather） | 设 tiling.cpp:693-712；读 cpp:48-54 / apt:50-56 |
| 单核 sort + GatherOut | 1 | totalLength<=sortLoopMaxElement 且非 FullLoad | MoeSortOneCore + MoeSrcToDstOp + MoeGatherOut（SplitN/SplitK 选 inputOffset） | 设 tiling.cpp:439-454,693；读 cpp:56-100 |
| 多核 sort + GatherOut | 2 | totalLength>sortLoopMaxElement | MoeSortMultiCore(VBS+VMS+SortOut) + MoeSrcToDstOp + MoeGatherOut | 设 tiling.cpp:443-444；读 cpp:66-69/88-91 |
| 单核 sort + SmallActiveRow gather | 3 | key1 + n/2>activateNum | MoeSortOneCore + MoeGatherOutSmallActiveRow | 设 tiling.cpp:702-704；读 cpp:62-65/92-95 |
| 多核 sort + SmallActiveRow gather | 4 | key2 + n/2>activateNum | MoeSortMultiCore + MoeGatherOutSmallActiveRow | 读 cpp:70-73/96-99 |

splitFlag（SPLIT_N/SPLIT_K/SPLIT_ACTIVATE_ROW）不进 TilingKey，由 gatherOutComputeParamsOp.splitFlag 在 kernel 读（gather_out.h）。

A5 差异（apt.cpp:30）：srcToDst 段 `__NPU_ARCH__==3510` 走 MoeSrcToDstSimtOp（src_to_dst_op_simt.h:66-84 LAUNCH_BOUND THREAD_NUM=2048），否则回退 MoeSrcToDstOp。

---

## moe_init_routing_quant_v2（sort + 量化融合，4 维 key 编码）

key = quantMode(0/1)*1000 + dropPadMode(0/1)*100 + (totalLength>sortLoopMaxElement)*10（tiling.cpp:602-613）。FullLoad 加 20000 base。

| 分支 | TilingKey | arch | 选择条件 | dispatch 模板 | trace |
|---|---|---|---|---|---|
| FullLoad 静态 quant | 20000 | A2A3 only | quantMode=0 && isFullLoad（仅 A2A3 可达，regBase 强制 false） | MoeV2FullLoadQuant（sort+quant 单 kernel 融合） | 设 tiling.cpp:604；读 cpp:59-66 |
| FullLoad 动态 quant | 21000 | A2A3 only | quantMode=1 && isFullLoad | MoeV2FullLoadDynamicQuant | 设 tiling.cpp:605；读 cpp:67-76 |
| dropless 静态 quant 单核 | 10000 | A2A3+A5 | quantMode=0, dropPadMode=0, totalLength<=sortLoop | Sort(OneCore)→ExpertTokenOut→SrcToDst→GatherQuant | 读 cpp:79-85 / apt.cpp:61-67 |
| dropless 静态 quant 多核 | 10010 | A2A3+A5 | + totalLength>sortLoop | Sort(MultiCore 4 路归并)→...→GatherQuant | 读 cpp:86-93 / apt.cpp:68-75 |
| droppad 静态 quant 单核 | 10100 | A2A3+A5 | quantMode=0, dropPadMode=1, totalLength<=sortLoop | Sort→ExpertTokenOut→SrcToDstWithCapacity→GatherQuant | 读 cpp:109-122 / apt.cpp:109-137 |
| droppad 静态 quant 多核 | 10110 | A2A3+A5 | + totalLength>sortLoop | 同上多核 sort | 读 cpp；apt.cpp |
| dropless 动态 quant 单核 | 11000 | A2A3+A5 | quantMode=1, dropless, totalLength<=sortLoop | A2A3: MoeV2SrcToDstAndGather 融合；A5: SrcToDstOpSimt+GatherDynamicQuantDropless | 读 cpp:124-131 / apt.cpp:145-151 |
| dropless 动态 quant 多核 | 11010 | A2A3+A5 | + totalLength>sortLoop | 同上多核 sort | 读 cpp / apt.cpp |
| droppad 动态 quant 单核 | 11100 | A2A3+A5 | quantMode=1, droppad, totalLength<=sortLoop | A2A3: SrcToDstAndGather；A5: SrcToDstWithCapacitySimt+GatherDynamicQuantDroppad | 读 cpp / apt.cpp:152-158 |
| droppad 动态 quant 多核 | 11110 | A2A3+A5 | + totalLength>sortLoop | 同上多核 sort | 读 cpp / apt.cpp |

sub-flag `histWithRegBase`（A5 内 kernel 类切换，不改 key）：regBase && expertNum<=256 → MoeV2ExpertTokenOutRegBase(dhistv2/chistv2)；否则纯 Simt（tiling_base.cpp:423 / tiling.cpp:376）。

---

## moe_init_routing_v2（母算子：4 维 key 编码，A2A3/A5 分轨）

key = `20000`(FullLoad) 或 `10000+sortMode*10000+dropPadMode*100`（generic），A5 加 11000 base 走 RegBase hist（tiling.cpp:592-616）。

### A2A3 generic / 910B3

| 分支 | TilingKey | 选择条件 | dispatch 模板 | trace |
|---|---|---|---|---|
| FullLoad 单核全量融合 | 20000 | isFullLoad（仅 non-regBase）：totalLength<=sortLoopMaxElement AND cols<=16376 AND dropPadMode!=1 AND UB 装得下 | MoeV2FullLoad（sort+expertTokens+expandedRowIdx+gatherX 单核融合） | 设 tiling.cpp:994-1015；读 cpp:207-214(generic)/153-161(910B3) |
| DROPLESS 单核排序 | 10001 | dropPadMode==0 AND totalLength<=sortLoopMaxElement | MoeV2SortOneCore + MoeV2ExpertTokenOut + MoeV2SrcToDstOp + MoeV2GatherOut | 读 cpp:216-245 / 163-205 |
| DROPLESS 多核排序 | 10002 | + totalLength>sortLoopMaxElement | MoeV2SortMultiCore + ... | 读 cpp:223-230 / 172-181 |
| DROP_PAD 单核排序 | 10011 | dropPadMode==1 AND totalLength<=sortLoop | + MoeV2SrcToDstWithCapacity | 读 cpp:246-259 / 193-200 |
| DROP_PAD 多核排序 | 10012 | + totalLength>sortLoop | 同上多核 sort | 读 cpp:223-230 |

### A5 regbase（histWithRegBase，expertNum<=256）

| 分支 | TilingKey | 选择条件 | dispatch 模板 | trace |
|---|---|---|---|---|
| DROPLESS + RegBase hist 单核 | 11001 | regBase + dropless + totalLength<=sortLoop + expertNum<=256 | MoeV2SortOneCore + MoeV2ExpertTokenOutRegBase(dhistv2) + MoeV2SrcToDstOpSimt + MoeV2GatherOutSimt/ScatterOutBatchRow | 设 tiling.cpp:597；读 cpp:65-77/79-87 |
| DROPLESS + RegBase hist 多核 | 11002 | + totalLength>sortLoop | 同上多核 sort | 读 cpp:71-77/79-87 |
| DROP_PAD + RegBase hist 单核 | 11011 | regBase + droppad + totalLength<=sortLoop + expertNum<=256 | 双 ExpertTokenOut(RegBase chist + Simt) + SrcToDstWithCapacitySimt + GatherOutSimt | 读 cpp:88-101/132-140/147-151 |
| DROP_PAD + RegBase hist 多核 | 11012 | + totalLength>sortLoop | 同上多核 sort | 读 cpp:71-77/88-118/132-151 |

注：A5 expertNum>256 时退回 10001/10002/10011/10012（Simt hist fallback）。ScatterOutBatchRow（scatterMode=1）需 cols 对齐 32B + k<=6 + dropPadMode!=1（tiling.cpp:924-927）。

---

## moe_init_routing_v2_grad（K 路 ReduceSum，A2A3 二分树 / A5 三模板）

| 分支 | TilingKey | arch | 选择条件 | dispatch 模板 | trace |
|---|---|---|---|---|---|
| Dropless/Activate/PositionPad0 × FP32/FP16/BF16 | 1000/1001/1002/1010/1011/1012/1100/1101/1102 | A2A3 only | 非 regbase（唯一模板 prio 10000）。base 1000 + (dropPad==1?+100) + (activeNum>0?+10) + (FP16?+1 / BF16?+2) | MoeInitRoutingV2GradDropless/Activate/PositionPad0Compute（二分树 K 路归约） | 设 tiling.cpp:110,230；读 cpp:47-82 |
| SplitH Dropless/PositionPad0/Active | 200001/200002/200003 | A5 prio 20000 | regBase + topK<=64(MIN_SPLIT_H_TOPK_THRESHOLD) + N<aivNum + N<hiddenSize/512/typeSize | MoeInitRoutingV2GradRegbaseSplitH→MoeInitRoutingV2GradSplitHCompute（跨核并 H） | 设 split_h_tiling_arch35.cpp:49-58,131；读 apt.cpp:44-61 |
| FullLoad Dropless/PositionPad0/Active | 300001/300002/300003 | A5 prio 30000 | regBase + canHiddenSizeFullLoad 或 topK<=10（否则 SetTilingFactor 返 GRAPH_PARAM_INVALID 降级到 40000） | MoeInitRoutingV2GradRegbaseFullLoad→MoeInitRoutingV2GradFullLoadCompute（整 K 一次归约） | 设 full_load_tiling_arch35.cpp:49-55,117-128；读 apt.cpp:62-79 |
| 多K分块 Dropless/PositionPad0/Active | 400001/400002/400003 | A5 prio 40000 | regBase 兜底（SplitH 不满足 + FullLoad 被拒） | MoeInitRoutingV2GradRegbase→MoeInitRoutingV2GradCompute（K 分 kUbFactor 段跨段累加） | 设 tiling_arch35.cpp:47-50,113-127；读 apt.cpp:80-97 |

---

## moe_init_routing_v3（多 quantMode，A2A3/A5 大 key 空间）

### A2A3（tiling.cpp:1167-1203）

| 分支 | TilingKey | 选择条件 | dispatch 模板 | trace |
|---|---|---|---|---|
| EMPTY_TENSOR | 3000000 | n==0 \|\| k==0 \|\| cols==0 | 核0 仅初始化 expertTokensCountOrCumsum=0 | 设 tiling.cpp:1169；读 cpp:120 |
| PERFORMANCE | 2000000 | shape 精确匹配（(1,7168)/(1,8)/(256,7168) BF16 + DYNAMIC_QUANT + KEY_VALUE，expert_range[0,256)）强制 aivNum=totalLength | MoeV3FullLoad（极致并行） | 设 tiling.cpp:996-1019,1182；读 cpp:144 |
| UNQUANTIZED_FULLLOAD / STATIC_QUANT_FULLLOAD / DYNAMIC_QUANT_FULLLOAD | 2100000/2200000/2300000+ep*10000+smooth*1000 | isFullLoad + quantMode 支持全载（A5 IsSupportFullloadQuantMode） | MoeV3FullLoadUnquantized/StaticQuant/DynamicQuant | 设 tiling.cpp:760-807,1173-1181；读 cpp:226-246 |
| 通用排序（含 counting-sort 拦截） | 1000000~1301000 | sortMode{0单核,1多核}*100000 + (quantMode+1)*10000 + rowIdxType*1000 + dropPadMode*100 | MoeSortOneCore/MultiCore + ExpertTokensCount + MoeGatherOut/DynamicQuant/StaticQuant/Droppad（actualExpertNum<=128 走 counting-sort） | 设 tiling.cpp:1199-1203；读 cpp:249-504 |
| gather-first（ep_=1） | 1200000/1201000/1300000/1301000 | ep_==1 且 n>=100 且 (expertEnd-expertStart)*8<=expertNum（IsGatherFirstFullLoad tiling.cpp:749-757） | MoeSortActualExpert + MoeGatherSortMultiCore + MoeSortMultiCorePerformance | 设 tiling.cpp:1184-1197；读 cpp:249-319 |

### A5（arch35 tiling_arch35.cpp:546-580）

| 分支 | TilingKey | 选择条件 | dispatch 模板 | trace |
|---|---|---|---|---|
| EMPTY_TENSOR | 同 3000000 | 同上 + cols==0 但 n*k>0 时初始化 expandedRowIdx/expandedScale | 核0 InitGlobalMemory | 设 arch35:550；读 apt.cpp:195 |
| FULLLOAD_UNQUANTIZED/STATIC_QUANT/DYNAMIC_QUANT | 200000/210000/220000 | isFullLoad（availUbSize=ubSize-64K SIMT DCache） | MoeV3FullLoadUnquantized/StaticQuant/DynamicQuant（SIMT FullLoadComputeExpertFirstIndexSimt） | 设 arch35:556-559,2118-2177；读 apt.cpp:254-311 |
| 通用排序（60+ key） | 10000000~11171000 | base 10000000 + sortMode*1000000 + quantModeFactor*10000 + rowIdxType*1000 + dropPadMode*100（quantModeFactor 把 18 种 quantMode 折叠） | MoeSortOneCore/MultiCore + ExpertTokensCount + RowIdxGather + 14 类量化 GatherOut(MXFP8/FP8group/MXFP8RS-AMAX/HIF8cast/pertensor/pertoken/MXFP4/FP8perblock/...) | 设 arch35:554-576,577-579；读 apt.cpp:315-649 |
| DropPad | 10000100/11000100 | dropPadMode=1 + quantMode=-1 + rowIdxType=GATHER + expert_range==[0,expertNum] | MoeV3RowIdxGatherDropPad + MoeV3GatherOutDropPad（UseCompactGatherOutDropPad 按 outputRows 遍历） | 设 arch35:2254-2266；读 apt.cpp:434-486 |

注：INT4 全载复用 DYNAMIC tilingkey，kernel 内用 quantMode 区分（apt.cpp:280-289）。

---

## moe_re_routing（AlltoAll token 重排，A2A3 单轴 / A5 2D）

| 分支 | TilingKey | arch | 选择条件 | dispatch 模板 | trace |
|---|---|---|---|---|---|
| Membase dtype 组合 | 100000/100010/100100/100110/100200/100210 | A2A3 only | 非 regbase。key=TILING_KEY_MAP[{tokenDtype,expertDtype}]：INT8+INT32/INT8+INT64/FP16+INT32/FP16+INT64/BF16+INT32/BF16+INT64。BF16 两 key 有 `#if !(3003\|\|3113)` 编译守卫 | KernelMoeReRouting<T1,T2,TScale>（单轴按 rankNum 分核） | 设 membase_tiling.cpp:57-64,178-182；读 cpp:33-97 |
| ReRegbase 2D 分核 | 200000/200100/200200 | A5 | regBase + rankNums<5(MIN_RANK_NUM) + expertNum!=1。无 scale→200000；scale FLOAT→200100；FP8/HIF8/FP4+FLOAT8_E8M0/FLOAT→200200（复用 int8_t 模板） | MoeReRoutingReRegbase（blockNumR×blockNumE 2D 分核） | 设 re_tiling.cpp:27-37,94；读 apt.cpp:53-83 |
| RRegbase 单轴分核 | 210000/210100/210200 | A5 | regBase + (rankNums>=5 OR expertNum==1)。scale 同上 | MoeReRoutingRRegbase（单轴按 rankNum 分核） | 设 r_tiling.cpp:26-36,89；读 apt.cpp:84-114 |

---

## moe_token_permute_with_routing_map（masked_select + sort + index_copy）

key = sortMode(1单核/2多核)*1 + SPLIT_D_MODE(2)*1 + PAD_KEY(9) + SIMT_KEY(10)（kernel.cpp:180-211，tiling.cpp:822-838）。

| 分支 | TilingKey | 选择条件 | dispatch 模板 | trace |
|---|---|---|---|---|
| 非pad 单核排序 + 整 token index_copy | 1 | paddedMode=false + totalLength<=sortLoopMaxElement + ubLeft>=2*oneTokenBtypeSizeAlign32 | GENERAL_OP_IMPL(MoeSortOneCore, MoeSortOneCore, MoeindexCopyOp, false) | 设 tiling.cpp:822；读 cpp:180 |
| 非pad 单核 + 切D（大 hidden） | 3 | 上 + ubLeft<2*oneTokenBtypeSizeAlign32（触发 SPLIT_D_MODE=2） | MoeSortOneCore + MoeindexCopySplitDOp | 设 tiling.cpp:1046-1055；读 cpp:182 |
| 非pad 多核排序 + 整 token | 2 | paddedMode=false + totalLength>sortLoopMaxElement | GENERAL_OP_IMPL(MoeSortMultiCore, MoeSortMultiCore, MoeindexCopyOp, false) | 设 tiling.cpp:824；读 cpp:183-184 |
| 非pad 多核 + 切D | 4 | 上 + SPLIT_D | MoeSortMultiCore + MoeindexCopySplitDOp | 读 cpp:185-186 |
| dropAndPad SIMD（A5） | 9 | paddedMode=true 且 (非 A5 或 A5+isSimd: cols>=620 且 numOutTokens>=aivNum/2) | A5: GENERAL_PAD_OP_IMPL_3510 + Gatherv2SimdTwoDim（三历史槽 LRU）；非 A5: GENERAL_PAD_OP_IMPL（无 token copy） | 设 tiling.cpp:838；读 cpp:195-202 |
| dropAndPad SIMT（A5） | 19 | paddedMode=true + regBase + NOT isSimd（cols<620 或 numOutTokens<aivNum/2） | GENERAL_PAD_OP_IMPL_3510 + Gatherv2SimtTwoDim（`__simt_vf__` 线程级 gather） | 设 tiling.cpp:681；读 cpp:203-208 |
| DEAD（无法到达） | 5/6/7/8 | ENABLE_NUMOUTTOKENS=4 定义但从未加到 tilingKey_（设计遗迹） | （ifNumOutTokens=true 变体，但 kernel 调用处硬编码 false） | tiling.cpp:43 注释 |

---

## moe_token_unpermute_with_routing_map_grad（permute 反向 scatter + reduce）

key = `mixKey*100 + paddedModeKey*10 + probKey`（tiling.cpp:465-471）。

| 分支 | TilingKey | 选择条件 | dispatch 模板 | trace |
|---|---|---|---|---|
| probNone_dropPadFalse | 0 | probTensor==null && dropAndPad==false && probDtype==tokenDtype | MoeTokenUnpermuteWithRoutingMapGradProbNoneDropPadFalse（纯索引搬运 MTE2→MTE3 无 V） | 设 tiling.cpp:147；读 cpp:29 |
| probNone_dropPadTrue | 10 | probTensor==null && dropAndPad==true | MoeTokenUnpermuteWithRoutingMapGradProbNoneDropPadTrue | 设同上；读 cpp:36 |
| probNotNone_dropPadFalse_sameDtype | 1 | prob 存在 + false + probDtype==tokenDtype | MoeTokenUnpermuteWithRoutingMapGradProbNotNoneDropPadFalse（最复杂：masked_select + ReduceSum 分档 + masked_scatter） | 设 tiling.cpp:248；读 cpp:43 |
| probNotNone_dropPadTrue_sameDtype | 11 | prob 存在 + true + 同 dtype | MoeTokenUnpermuteWithRoutingMapGradProbNotNoneDropPadTrue | 设 tiling.cpp:190；读 cpp:50 |
| probNotNone_dropPadFalse_mixDtype | 101 | prob 存在 + false + BF16主输入配 FLOAT probs | 同 key=1，ProbsT=float | 读 cpp:57 |
| probNotNone_dropPadTrue_mixDtype | 111 | prob 存在 + true + mixDtype | 同 key=11，ProbsT=float | 读 cpp:64 |

注：A2A3 与 A5（apt.cpp:23-70，arch35/*.h）key 相同，base 类共享；A5 差异仅在 probGradGm 初始化方式（Fill GM 替代 InitOutput）与个别同步点（VToMTE3Sync 替代 EnQue/DeQue，arch35 prob_not_none_drop_pad_false.h:84-93 / prob_not_none_drop_pad_true.h:57-73,152）。

---

## 关键阈值汇总（跨算子，已 trace 源）

| 阈值 | 值 | 用途 | trace |
|---|---|---|---|
| sortLoopMaxElement | (ubSize-aivNum*32)/(4*2*4)/32*32 | 单核 sort 容量（init_routing 系列 / token_permute） | init_routing tiling.cpp:331；init_routing_v2 tiling.cpp:557-560；init_routing_quant_v2 tiling_base.cpp:396-397 |
| MAX_COLS_ONE_LOOP | 16376 | FullLoad cols 上限 | init_routing tiling.cpp:32；init_routing_v2 tiling.cpp；init_routing_quant_v2 base.cpp:40 |
| MAX_COL_IN_UB（gating） | 98304 / 8160 | EKFullLoad col 上限（softmax / softmax_v2） | tiling_e_k_full_load.cpp:38 / tiling_ek_fullload.cpp:30 |
| ONE_REPEAT_SORT_NUM | 32 | Sort32 repeat 单位 | gating e_k_fullload.h:154；arch35 tiling:125 |
| MAX_EXPERT_NUM（gating） | 2048 | expertCount 上限 | tiling.cpp:37；arch35 tiling:114 |
| MAX_K（gating） | 1024 | topK 上限 | infershape.cpp:26 |
| MAX_K_FOR_HASH（gating） | 64 | hash 模式 K 上限（A5） | arch35 tiling:48 |
| VL_FLOAT_SIZE（A5） | 64 | RegTensor float 元素数（vector_reg_width/sizeof(float)=256/4） | regbase.h:32 |
| BATCH_COPY_EXPERT_NUM | 4 | finalize KHFullLoad K 全载上限 | arch35.cpp:63 |
| BOUND_K_V2 | 256 | finalize K 分块阈值 | membase.cpp:426 |
| NETWORKSIZE2_V2 | 5120 | finalize OptimizedCutH 硬编码 LLM hidden | membase.cpp:645 |
| HIST_REGBASE_MAX_EXPERT_NUM | 256 | dhistv2/chistv2 reg 容量上限 | regbase.h:24,25 |
| SCATTER_MODE_MAX_K | 6 | init_routing_v2 scatter 分支 K 上限 | tiling.cpp:63 |
| THREAD_NUM（SIMT LAUNCH_BOUND） | 2048 | A5 SIMT 线程束 | common.h:21；src_to_dst_op_simt.h:66 |
| SIMT_UB_SIZE_BYTE | 40960 | A5 SIMT 预留 UB | init_routing tiling.cpp:53 |
| MIN_RANK_NUM（re_routing） | 5 | A5 2D vs 单轴分核切换 | re_tiling.h:32 |
| MIN_SPLIT_H_TOPK_THRESHOLD（grad） | 64 | init_routing_v2_grad SplitH topK 上限 | split_h_tiling_arch35.cpp:56 |
| MAX_FULL_LOAD_CNT（grad） | 10 | init_routing_v2_grad FullLoad topK 上限（超则降级） | full_load_tiling_arch35.cpp:117-128 |
| MRG_LIST_NUM | 4 | MrgSort4 路输入数（多核归并对齐 4^x） | tiling.cpp:23；init_routing_v2 tiling.cpp:118 |
| MAX_INDICES_NUM（permute） | 512 | topK 上限 | tiling.cpp:36,457-462 |
| SIMD_B32_THRES（permute A5） | 620 | dropAndPad SIMD vs SIMT 切换（cols 阈值） | tiling.cpp:660 |
| COUNTING_SORT_THRESHOLD（v3） | 1536 | counting-sort 实际专家数上限 | tiling.cpp 注释 |
