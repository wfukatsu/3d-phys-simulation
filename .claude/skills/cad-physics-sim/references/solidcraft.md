# SolidCraft との連携

SolidCraft 0.45.0(ヘッドレス)で確認した内容。モデリング自体の作法は SolidCraft の
`skill_reference`(`solidcraft-modeling`、機構は `solidcraft-mechanisms`)に従う。

## 保存先の制限

SolidCraft の MCP サーバーは、許可されたフォルダ以外への `save` / `export` を拒否する。

```
... outside the folders this agent may use (<許可フォルダ1>, <許可フォルダ2>); allow another folder with `--allow-path DIR`
```

対処:

1. エラー文に出る許可フォルダ(セッションごとの一時フォルダ)の下に `mkdir -p <許可フォルダ>/<名前>` する。フォルダが無いと別のエラーになる。
2. そこへ `save` と `export` をする。
3. シェルで `runs/<名前>/` へコピーする。URDF は同名プレフィックスの STL も一緒にコピーする。

これは意図された制限なので、MCP の設定を勝手に書き換えない。毎回のコピーを無くしたい場合は、ユーザーに
「SolidCraft の MCP サーバーの起動引数に `--allow-path <プロジェクトのフォルダ>` を足す」ことを提案する。

ヘッドレスのセッションではユーザーに画面が見えない。形を見せたいときは `screenshot` の結果か、シミュレーションの図を示す。

## 単位と座標

- SolidCraft は mm・度、Z が上。STEP は mm のまま出る(gmsh もそのまま mm で読む)。
- URDF は m・kg・rad に変換済みで出る。リンクの原点は CAD のワールド原点、重心は `inertial` に入る。
- 仕様の座標は mm、物理量は SI。変換はスクリプト内の 1 か所で行うので、仕様側で mm を m に直さない。

## FEM 用の形状

- **面の点を取る**: `body_topology {"body": "<名前>"}` の各面の `point`(面上にあることが保証された点)と `centroid`、`area`、`normal` を見て、荷重面・拘束面を選ぶ。出力が大きいので、部品が単純なら自分の寸法から面の中央を計算してもよい(箱の x 端面の中央は `[L, 0, 0]` など)。ただし穴のある面では重心が穴に落ちる。
- **荷重範囲を面として切り出す**: 面の一部だけに荷重をかけたいときは、その範囲が独立した面になるよう、浅い段差(0.01 mm でなく、形として意味のあるボス・座面)や別ボディの結合で分ける。
- **鋭い入隅は応力特異点になる。** 実物に R があるならフィレットを付ける。ピーク応力が評価対象なら必須。
- **対称性を使う**: 半分だけモデル化し、切断面に `displacement` で法線方向のみ 0 を与えると、計算が軽くなり拘束も安定する。
- **薄板・細長い部材**は要素数が増える。板厚方向に 2 次要素が 2 層以上入る `size_mm` を目安にする。
- 体積は `measure {"summary": true}` で取り、`expected_volume_mm3` に書く。

## 剛体用のアセンブリ

1. 部品のボディを作る。位置は**シミュレーション開始時の位置**にする(床は z = 0)。
2. 動く単位ごとに `component.create {"name": ..., "parent": "root", "activate": false}` → `component.move_bodies`。
3. 最初のトップレベル部品は自動で接地(grounded)される。台座・フレームにしたい部品を最初に作るか、`occurrence.ground` で付け替える。
4. ジョイントは、部品を置いた状態のまま `joint.as_built {"type": "revolute", "a": "Frame", "b": "Arm", "at": {"occurrence": "Arm:1", "point": [x, y, z], "z": [ax, ay, az]}, "name": "hinge"}` で付ける。`name` が URDF のジョイント名になり、仕様の `actuators` や `initial.joints` で使う。
5. `material.assign` で材料を割り当てる(質量と慣性の元)。
6. `export {"path": ".../<名前>.urdf"}`。

URDF の中身で知っておくこと:

- 先頭に空の `base_link` があり、ジョイントの無い部品は `fixed` ジョイントでそこに固定されている。**接地していない部品も固定で出る**ので、落下・衝突させる部品は仕様の `free_bodies` に書く(スクリプトが自由関節に置き換える)。
- `revolute` で角度制限が無いものは `continuous` として出る。制限を付けたいときは SolidCraft のジョイントに `limits` を与える(回転は度、直動は mm。例: `"limits": [[-300, 0]]`)。URDF には rad・m に換算されて出る。
- 直動は `joint.as_built` の `"type": "slider"` で、`at` の `z` が動く向き。URDF には `prismatic` として出る。可動範囲の端はストッパーとして働く(確認済みの例: `selftest/slider-stop`)。
- 閉ループを閉じるジョイントは URDF に出ない(URDF は木構造)。四節リンクなどの閉ループ機構は、このスキルの剛体バックエンドではそのまま扱えない。SolidCraft の `motion.study` / `joint.drive` で運動学を確認し、力が必要ならその旨を伝える。
- エクスポートの警告「joint effort and velocity limits are not given」は無視してよい(MuJoCo 側では使わない)。
- 衝突形状は STL の**凸包**になる。穴・ポケット・コの字形は埋まったものとして接触する。接触がその内部で起きるなら、部品を凸な複数コンポーネントに分けて `joint.rigid_group` か固定ジョイントでまとめる。スクリプトは凸包との体積差が 3 % を超えると警告する。

## 質量の検算

体積 [mm³] × 密度 [g/cm³] ÷ 1000 = 質量 [g]。URDF の `<mass>`(kg)と一致するか見る。
例: 72000 mm³ × 2.7 ÷ 1000 = 194.4 g → `0.1944`。

## 寸法を振る

`set_parameter` で値を変える → `measure` で体積と bbox を確認 → 同じ手順でエクスポート。
複数の値を試すだけなら `check_parameters {"set": {"L": "150 mm"}}` が形状の成否と体積を返し、設計を元に戻す。
