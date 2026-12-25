# 岩石物理正演模拟（原创实现）

一套从已发表闭式公式独立实现的岩石物理正演程序，仅依赖 `numpy`、`scipy`、`matplotlib`，不调用任何第三方岩石物理库（无 bruges / lasio / rockphypy）。

## 正演链路

```
多矿物基质      Hashin-Shtrikman (1963) 上下界 + Hill 平均
      ↓
双孔隙干骨架    Berryman (1980a,b) 自洽近似 SCA
                · 硬孔 α ≈ 1（气孔 / 杏仁体）
                · 软孔 α ≪ 1（微裂隙）
      ↓
孔隙流体        Brie et al. (1995) 水 / 油 / 气混合
      ↓
流体饱和        Gassmann (1951) 体模量饱和（剪切模量不变）
      ↓
弹性参数        Vp、Vs、K、G、E、ν、ρ、AI、SI、Vp/Vs
```

### 公式出处

1. **Hashin-Shtrikman-Walpole N 相界限**
   `K_HS = [Σ f_i/(K_i + 4μ_ref/3)]⁻¹ − 4μ_ref/3`；
   `μ_HS = [Σ f_i/(μ_i + ζ_ref)]⁻¹ − ζ_ref`；
   `ζ_ref = μ_ref(9K_ref + 8μ_ref)/[6(K_ref + 2μ_ref)]`。
   下界取最软端元，上界取最硬端元，基质取二者 Hill 平均。
2. **Berryman (1980b) SCA 椭球几何因子**
   `Σ f_i (K_i − K_SC) P_i = 0`，`Σ f_i (μ_i − μ_SC) Q_i = 0`；
   `P = T_iijj/(3K_m + 4μ_m)`，`Q = (T_ijij − T_iijj/3)/[5(μ_m + ζ_m)]`；
   `T_iijj = 3F₁/F₂`，`T_ijij − T_iijj/3 = 2/F₃ + 1/F₄ + (F₄F₅ + F₆F₇ − F₈F₉)/(F₂F₄)`，
   其中 `F₁…F₉`、`θ(α)`、`f(α)` 按 Berryman (1980b) 附录计算；球体（α=1）用解析极限避免数值相消。
3. **Brie et al. (1995)**：`K_f = (S_w K_w^e + S_o K_o^e + S_g K_g^e)^(1/e)`。
4. **Gassmann (1951)**：`K_sat = K_dry + (1 − K_dry/K_min)² / [φ/K_f + (1−φ)/K_min − K_dry/K_min²]`。

## 运行

```bash
python -m pip install -r requirements.txt
python rock_physics_forward.py            # 自测 + 正演 demo
python rock_physics_forward.py --selftest # 仅运行解析自测
python rock_physics_forward.py --demo     # 仅运行正演与敏感性分析
```

## 自测（8/8 通过）

- HS 上下界包含关系与单矿物精确退化解
- 球形 SCA 与 Berryman (1980a) 球形解析方程残差 < 1e-15
- 椭球 P、Q 在 α → 1 时收敛到球体解析值
- Gassmann 极限：φ → 0 与 K_f → 0（真空）
- 物理单调性：软孔增加 / 孔隙度增加 / 含气饱和度增加均使 Vp 下降

## 示例算例与结果

五端元矿物（石英 35%、长石 25%、辉石 10%、黏土 10%、火山玻璃 20%），
硬孔 φ=0.120（α=1.0）、软孔 φ=0.015（α=0.01）：

| 含气饱和度 Sg | K_fluid (GPa) | K_sat (GPa) | Vp (m/s) | Vs (m/s) | Vp/Vs | AI (10⁶ SI) |
|---|---|---|---|---|---|---|
| 0.00 | 2.6000 | 19.897 | 3742.7 | 2079.8 | 1.7995 | 9.037 |
| 0.40 | 2.1929 | 18.799 | 3721.3 | 2102.3 | 1.7701 | 8.794 |
| 0.80 | 1.5205 | 16.815 | 3646.5 | 2125.5 | 1.7156 | 8.430 |
| 1.00 | 0.0200 | 11.421 | 3329.7 | 2137.4 | 1.5578 | 7.613 |

干骨架 K_dry = 11.338 GPa；vs 全水饱和相比，全气饱和使 Vp 下降 11.0%、AI 下降 15.8%、Vp/Vs 下降 13.4%。

产物：`gas_saturation_sweep.csv`、`gas_saturation_velocity.png`、`soft_pore_sensitivity.png`。

## 模型假设与适用边界

- 各向同性、低频（Gassmann 条件）、连通孔隙、矿物与骨架弹性参数已知；
- 示例矿物/流体模量为说明性取值，实际井资料应用需按岩性与地层条件重新标定；
- 在 α = 0.01 且软孔占比较高（> ~25% 总孔隙）时，SCA 会预测骨架刚度崩溃，此时模型不再适用；敏感性图因此限定在软孔占比 0–20%。

## 许可

MIT
