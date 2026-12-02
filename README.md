# 3d-phys-simulation

3D モデルから物理シミュレーションまでを Claude Code で通すための作業リポジトリです。2 つのものが入っています。

1. **`cad-physics-sim` スキル**: SolidCraft で作った部品を、構造解析(FEM)と剛体シミュレーションにかけ、解析解と照合したレポートを出す Claude Code スキル。
2. **大手町の台風シミュレーション**: 実在の街並みの 3D モデルを作り、台風の風がビルの間をどう抜けるかを流体計算して動画にした事例。

[![ビル群を抜ける風](docs/images/typhoon_overview.jpg)](https://youtu.be/-r75kP89ql4)

画像をクリックすると YouTube の動画が開きます。

## 大手町を吹き抜ける台風の風

| | |
|---|---|
| 動画(YouTube、66 秒) | https://youtu.be/-r75kP89ql4 |
| 動画(高画質の元ファイル) | [リリースの otemachi_typhoon.mp4](https://github.com/wfukatsu/3d-phys-simulation/releases/latest) |
| 3D モデル(glb、テクスチャ付き) | [リリースの otemachi.glb](https://github.com/wfukatsu/3d-phys-simulation/releases/latest) |
| 計算結果のレポート | [runs/otemachi-typhoon/out/report.md](runs/otemachi-typhoon/out/report.md) |
| 数値(JSON) | [runs/otemachi-typhoon/out/results.json](runs/otemachi-typhoon/out/results.json) |

### 何を計算したか

- **街並み**: 国土交通省 Project PLATEAU の 3D 都市モデル(千代田区 2025 年度、LOD2)から、大手町・丸の内の 2,654 棟を変換した。範囲は東西 1.5 km、南北 1.8 km。高さ 100 m 以上のビルが 62 棟ある。
- **風**: 建築基準法の東京 23 区の設計用の風(再現期間 50 年の台風相当)を南風として与えた。地上 10 m で平均 27 m/s、上空 100 m で 43 m/s。実在の台風の再現ではない。
- **解き方**: 格子ボルツマン法の LES(D3Q19、正則化衝突、スマゴリンスキーモデル)。格子 4 m、4,500 万セル。Apple M3 Pro の GPU で 140 秒ぶんを 76 分で計算した。

![3D モデル](docs/images/model_overview.jpg)

### 結果

- 大手町の地上 2 m では、平均風速の中央値は 10 m/s。歩行面の 59 % は流入風の半分以下に弱まる。
- 流入風より強くなるのは歩行面の 5 %。最大は日本工業倶楽部会館付近の通りで、平均 46 m/s(同じ高さの流入風の約 2 倍)、60 秒間の瞬間最大は 64 m/s。
- 上空では、高層ビルの風上側の角と屋上の上で加速し、ビルの背後に弱風域ができる。

![地上 2 m の平均風速](runs/otemachi-typhoon/out/fig_pedestrian_mean.png)

| 歩行者の高さの風速(動画の一場面) | 最も風の強い通りの低空飛行 |
|---|---|
| ![地上 2 m の風速](docs/images/typhoon_map.jpg) | ![通りを低く飛ぶ](docs/images/typhoon_street.jpg) |

### 検証

| 検証 | 結果 |
|---|---|
| せん断波の減衰(厳密解) | 差 0.06 %、合格 |
| 角柱の抗力係数(風洞実験 2.1) | 2.02、差 4 %、合格 |
| 角柱の渦放出の周波数(風洞実験 0.13) | 0.16、差 25 %、**不合格** |
| 流入風の分布の維持(高さ 10〜200 m) | 最大差 4 %、合格 |
| 質量保存、マッハ数 | 合格 |
| 格子 8 m との比較(地上の平均風速) | 中央値の差は流入風速の 12 %、合格 |

### 限界

この計算は風の通り道の傾向を見るためのもので、設計や防災の判断に使える精度ではありません。

- ビル背後の渦の周期は実際より短めに出ている可能性がある(上の表の不合格項目)。
- 格子を変えると、地点ごとの値は流入風速の 1〜3 割ほど変わる。
- 樹木、幅 10 m 未満の路地、ピロティ、地形の起伏、風向と風速の時間変化は含まない。建物は真上から見た高さで立体化している。
- 実測や風洞実験との照合はしていない。

### 再現手順

Python 3.12 と [uv](https://docs.astral.sh/uv/)、Apple Silicon の Mac(GPU は Taichi の Metal バックエンド)で動かしました。

```sh
cd runs/otemachi-typhoon
# PLATEAU の CityGML(建物・道路・橋・水面)を data/plateau/ に置く。入手先は下の「データの出典」
uv run --project . python 01_parse_plateau.py     # CityGML → 三角形(約 15 分)
# data/texture_urls.txt のテクスチャを data/textures/ に取得する
uv run --project . python 02_validate_solver.py   # ソルバーの検証
uv run --project . python 03_build_model.py       # glb と高さマップ
uv run --project . python 04_run_wind.py          # 風の計算(約 76 分、出力 5 GB)
uv run --project . python 04_run_wind.py --dx 8 --tag dx8 --no-snapshots   # 格子の比較用
uv run --project . python 06_report.py            # 集計、図、レポート
uv run --project . python 05_render_video.py      # 動画
```

| ファイル | 役割 |
|---|---|
| `01_parse_plateau.py` | CityGML を読み、原点(北緯 35.6862 度、東経 139.7650 度)まわりのメートル座標の三角形にする |
| `03_build_model.py` | テクスチャをアトラスにまとめて glb を書き出す。計算用の高さマップも作る |
| `lbm.py` | 格子ボルツマン法のソルバー(Taichi) |
| `02_validate_solver.py` | 厳密解と風洞実験値との照合 |
| `04_run_wind.py` | 街並みをボクセル化して風を計算する。想定の風と計算領域はこのファイルの先頭で決めている |
| `06_report.py` | 風速の集計、検証、図、`report.md` |
| `05_render_video.py`、`citymesh.py` | 計算した流れに粒子を乗せ、3D モデルと合わせて描画する |

## cad-physics-sim スキル

`.claude/skills/cad-physics-sim/` にあります。Claude Code でこのリポジトリを開くと使えます。SolidCraft の MCP サーバーが必要です。

- **できること**: 線形の静解析、固有振動、定常熱伝導(gmsh + scikit-fem)、落下・衝突・ジョイント機構の剛体シミュレーション(MuJoCo)。結果は解析解と照合して合否を出す。
- **対象外**: 流体、塑性・大変形、FEM での部品間接触。大手町の計算がスキルの外にあるのはこのため。
- **自己テスト**: `selftest/` に解析解つきの 9 ケースがある。
- **使い方と仕様**: [SKILL.md](.claude/skills/cad-physics-sim/SKILL.md)、[references/](.claude/skills/cad-physics-sim/references/)

`runs/` には、スキルで実行した 5 つの例(片持ち梁、穴あき板、箱の落下、振り子、直動ジョイント)の入力と結果が入っています。`runs/summary.mp4` はそれらをまとめた動画です。

## データの出典

建物・道路・橋・水面の形状とテクスチャは、国土交通省 [Project PLATEAU](https://www.mlit.go.jp/plateau/) の「3D 都市モデル(Project PLATEAU)千代田区(2025 年度)」を加工して使っています。リリースに添付した `otemachi.glb` と動画も、このデータを加工したものです。PLATEAU のデータは [PLATEAU のサイトポリシー](https://www.mlit.go.jp/plateau/site-policy/)に従って利用してください。

CityGML は [PLATEAU VIEW の API](https://docs.plateauview.mlit.go.jp/api/rest/)(メッシュコード 53394610、53394611、53394620、53394621、53394630、53394631 の bldg・tran・brid と、533946 の wtr)から取得しました。

## ライセンス

このリポジトリのコードとドキュメントは [MIT ライセンス](LICENSE)です。PLATEAU のデータを加工した 3D モデル、画像、動画には、上の「データの出典」の条件が適用されます。
