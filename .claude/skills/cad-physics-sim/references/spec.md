# sim_spec.json の仕様

目次: 共通 / fem(メッシュ、面の指定、境界条件、結果) / rigid(項目、結果) / checks と解析解の式

**単位**: 座標(面を指す点、箱、`z_mm`、`size_mm`)は mm。それ以外はすべて SI(m, kg, s, N, Pa, W, K または ℃)。
温度は ℃ でも K でもよいが、一つの仕様の中で混ぜない。

## 共通

| キー | 必須 | 内容 |
|---|---|---|
| `name` | ○ | 識別名 |
| `backend` | ○ | `fem` または `rigid` |
| `title`, `question` | | レポートの見出しと「問い」 |
| `assumptions` | | 文字列の配列。レポートの「前提と仮説」に載る |
| `discussion` | | レポートの「考察」に載る文章(Markdown) |
| `checks` | | 解析解との照合(末尾の節) |

ファイルのパスは仕様ファイルからの相対パス。出力は仕様と同じフォルダの `out/`。

## fem

| キー | 必須 | 内容 |
|---|---|---|
| `analysis` | ○ | `static` / `modal` / `thermal` |
| `geometry.file` | ○ | STEP ファイル(mm) |
| `geometry.expected_volume_mm3` | 推奨 | CAD で測った体積。0.5 % 以上違うと止まる |
| `material` | ○ | 材料名(`materials.json`)、または `{"E":..,"nu":..,"rho":..,"k":..,"yield":..}`、または `{"base":"Steel","E":2.1e11}` のような上書き |
| `mesh.size_mm` | | 要素の最大寸法。省略時は外形(バウンディングボックス)の最小辺の 1/2 で、対角長の 1/100〜1/15 に収める。外形より薄い壁があるときは、壁厚の 1/2 程度を自分で指定する |
| `mesh.min_size_mm`, `mesh.elements_per_circle` | | 曲面まわりの細かさ(既定は size/20、円周 32 分割)。`--convergence` の 2 回目は寸法を 1/1.5、円周分割を 1.5 倍にする |
| `bcs` | | 境界条件の配列 |
| `gravity` | | `[gx, gy, gz]` m/s²。static で自重を入れるとき(`rho` が必要) |
| `modal.modes` | | 求めるモード数(既定 6) |
| `heat_source` | | thermal の体積発熱 W/m³ |

必要な物性: static は `E`, `nu`(自重ありなら `rho`、安全率を出すなら `yield`)。modal は `E`, `nu`, `rho`。thermal は `k`。

複数のボディを含む STEP は、接している面で節点を共有させ、**一体に接着した単一材料の部品**として解く(警告が出る)。接していないボディが混ざっていると止まるので、解析したいボディだけを `export {"bodies": [...]}` で出す。

### 面の指定(`faces`)

| 書き方 | 意味 |
|---|---|
| `{"point": [x, y, z]}` | この点が乗っている面 1 つ |
| `{"points": [[..], [..]]}` | 複数の面 |
| `{"box": [[x0,y0,z0],[x1,y1,z1]]}` | 箱の中に完全に入る面すべて |
| `{"rest": true}` | 他の条件が使っていない面すべて(対流を「残り全部」にかけるときなど) |

点は SolidCraft の `body_topology` が返す面の `point` を使う。許容誤差は要素寸法の 15 %。

### 境界条件(`bcs[].type`)

static:

| type | value | 意味 |
|---|---|---|
| `fixed` | — | 全方向を固定 |
| `displacement` | `[ux, uy, uz]` m、`null` は自由 | 強制変位。`[0, null, null]` で x だけ拘束(対称面、ローラー支持) |
| `force` | `[Fx, Fy, Fz]` N | 面全体にかかる**合力**。面に一様分布させる |
| `pressure` | Pa | 面を押す向きが正 |

x, y, z それぞれについて、どこかの面で拘束されていないと「滑る」として止まる。

modal: `fixed` と `displacement`(値は 0 として扱う)。拘束が部品を全方向に止めていない場合(条件なしの自由‐自由、ローラー支持など)は、ゼロに近い剛体モードを除いて弾性モードだけを返し、除いた数を `rigid_body_modes_dropped` に入れる。

thermal:

| type | 値 | 意味 |
|---|---|---|
| `temperature` | `value` | 面の温度を固定 |
| `heat_flux` | `value` W/m² | 流入が正 |
| `heat_power` | `value` W | 面全体への合計入熱 |
| `convection` | `h` W/m²K, `T_inf` | 対流冷却 |

`temperature` か `convection` が最低 1 つ必要(無いと温度が定まらない)。条件を付けない面は断熱。

`label` を付けるとレポートの表に名前が出る。

### 結果のキー(`out/results.json` の `results`、checks の `compare` に使える)

- static: `max_displacement` [m], `max_von_mises`, `p99_von_mises` [Pa], `strain_energy` [J], `equilibrium_error`, `safety_factor_p99`, `safety_factor_peak`。ほかに `reaction_force`, `applied_force`, `max_displacement_at_mm`, `max_von_mises_at_mm`。`max_von_mises` は各要素内の積分点の最大、`p99_von_mises` は体積で重み付けした 99 パーセンタイル。`--convergence` を付けると `results.json` の `convergence` に細かいメッシュでのピーク応力と変化率が入る
- modal: `first_frequency`, `frequency_1` … `frequency_6` [Hz], `mass` [kg], `frequencies_hz`
- thermal: `max_temperature`, `min_temperature`, `temperature_span`, `heat_through` [W], `heat_balance_error`, `heat_flows`

場のデータは `out/fields.vtu`(ParaView)と `out/fields.npz`(SI、節点座標は m)。

## rigid

```json
{
  "name": "box-drop",
  "backend": "rigid",
  "model": {"file": "box.urdf"},
  "free_bodies": ["Crate"],
  "ground": {"z_mm": 0, "friction": 0.6},
  "time": {"duration": 1.2, "dt": 0.0005},
  "record": {"fps": 60, "video": true},
  "checks": [{"formula": "free_fall", "params": {"h": 0.5},
              "compare": {"first_contact_time": "time"}, "tol": 0.01}]
}
```

| キー | 内容 |
|---|---|
| `model.file` | SolidCraft が出力した URDF。STL は同じフォルダに置く |
| `free_bodies` | 自由に動かすリンク名(= コンポーネント名)。ジョイントで保持されている部品は書かない |
| `ground` | `{"z_mm": 0, "friction": 0.6}`。省略または `true` で z = 0 の床。不要なら `false` |
| `gravity` | 既定 `[0, 0, -9.80665]` |
| `time.duration`, `time.dt` | 既定 2.0 s、0.001 s。手のひら大の部品の衝突は 0.0005 以下を勧める |
| `contact.friction` | 部品の摩擦係数(既定 0.6)。2 物体間では大きいほうが使われる |
| `contact.solref` | 接触の硬さ `[時定数, 減衰比]`。既定は `[max(2·dt, 0.002), 1]`。時定数は `2·dt` 未満にしない |
| `joint_damping` | 全ジョイントの粘性減衰 [N·m·s/rad または N·s/m] |
| `initial.joints` / `initial.joints_deg` | `{"hinge": 10}` のようにジョイントの初期値(rad・m / 度) |
| `initial.velocity` | `{"Crate": [vx, vy, vz, wx, wy, wz]}` 自由物体の初速 |
| `actuators` | `[{"joint": "hinge", "type": "position", "kp": 50, "kv": 5, "target_deg": [[0, 0], [1, 90]]}]`。type は `position` / `velocity` / `motor`。目標は定数か `[[時刻, 値], ...]`(線形補間)。`target` は rad・m・rad/s・N·m、`target_deg` は度 |
| `record` | `fps`、`video`、カメラの `azimuth` / `elevation` / `distance` |

初期配置は CAD のまま。ジョイント名は SolidCraft で付けた名前(`joint.as_built` の `name`)。

結果のキー: `first_contact_time` [s](接触が起きなければ `null`。これを照合に使うと不合格になる), `max_speed` [m/s](部品の重心速度の大きさの最大), `max_penetration`, `rest_penetration` [m], `at_rest`, `final_speed` [m/s], `final_angular_speed` [rad/s], `energy_drift_before_contact`, `final_z_<部品名>` [m]、ジョイントごとに `joint_final_<名前>`、アクチュエータなしで、可動範囲の端に当たらずに往復運動していれば `joint_period_<名前>` [s]。可動範囲つきのジョイントには `joint_overshoot_<名前>`(範囲を超えた量の最大)と、最初に端に当たった時刻 `first_joint_limit_time`(当たらなければ `null`)。ほかに `final_com`, `joints`, `mass`。
時系列は `out/trajectory.csv`(重心位置、エネルギー)と `out/trajectory.npz`。

## checks と解析解の式

```json
{"formula": "cantilever_tip_load",
 "params": {"P": 100, "L": 0.2, "E": 2.05e11, "b": 0.02, "h": 0.01, "nu": 0.29},
 "compare": {"max_displacement": "deflection"},
 "tol": 0.05}
```

`compare` は `{結果のキー: 式が返すキー}`。相対誤差が `tol` 以下なら合格。一覧と引数は次で確認する。

```bash
uv run --project SKILL_DIR python SKILL_DIR/scripts/analytic.py list
```

| 式 | 返す量 | 使いどころ |
|---|---|---|
| `cantilever_tip_load` | `deflection`, `stress_max` | 片持ち、先端荷重(`nu` を渡すとせん断たわみ込み) |
| `cantilever_uniform_load` | `deflection`, `stress_max` | 片持ち、等分布荷重・自重(w = ρ·g·A) |
| `simply_supported_center_load`, `fixed_fixed_center_load` | `deflection`, `stress_max` | 両端支持・両端固定の中央荷重 |
| `axial_bar` | `elongation`, `stress` | 引張・圧縮 |
| `plate_hole_tension` | `stress_max`, `stress_nominal`, `Kt` | 中央に丸穴のある平板の引張(穴の縁のピーク応力) |
| `fillet_or_notch` | `stress_max` | 便覧の応力集中係数 Kt を公称応力に掛ける |
| `thermal_expansion` | `elongation` | 熱膨張量 |
| `beam_frequency` | `frequency` | 梁の曲げ固有振動(`support`: cantilever / fixed_fixed / simply_supported、`mode` 1〜3) |
| `spring_mass` | `frequency`, `period`, `damping_ratio` | ばね‐質量系 |
| `slab_conduction` | `heat_rate`, `heat_flux` | 両面温度固定の壁 |
| `slab_conduction_convection` | `heat_rate`, `surface_temperature` | 片面加熱・片面対流 |
| `lumped_cooling` | `time_constant`, `temperature` | 集中定数の冷却(Bi < 0.1) |
| `free_fall` | `time`, `impact_speed` | 落下。`h` は床までの**隙間** |
| `pendulum`, `physical_pendulum` | `period`, `frequency` | 振り子(小振幅)。`physical_pendulum` は支点まわりの慣性と重心距離 |
| `harmonic_time_to` | `time` | 周期 `period` の振動を変位 `start` から静かに放し、`target` に初めて達するまでの時間(ストッパーに当たる時刻の照合用。`start` と `target` は同じ単位) |
| `incline` | `acceleration`, `slides` | 斜面上の物体 |

梁の式の `h` は曲げ方向の寸法、`b` は幅。まず変位で照合する(応力は特異点とメッシュに敏感)。応力集中が問いの主題なら、`max_von_mises` を `plate_hole_tension` などの `stress_max` と照合し、`--convergence` でピークの収束を確かめる。
