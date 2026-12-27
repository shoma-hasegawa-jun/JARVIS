# AIに仕事を任せても、最後の決定権を人が持ち続けるには

**JARVIS** は、自分のPCの中で動く、個人用AIアシスタントの土台です。**AIが勝手に実行しない、知らないことを知っていると言わない**ことを、仕組みとテストで守ります。

![デモの実際の出力。紛れ込んだ危険な指示の隔離、本人の承認、出典付きの検索、秘密情報の拒否、暗号化した控えと復元、忘却、記録の確認を順に示す](docs/images/demo.png)

> **一番の発見**：自作の練習問題では記憶検索の正答率が93.8%（30/32問）でした。ところが、実際の利用履歴から作った未見の問題では3/44問しか合格しませんでした。そこから原因を分けて直し、6回目の未見テストでは28/34問、誤った断定は0件です。それでも合格基準の29問に1問届かなかったため、「未完了」と記録しています。

`Python` `SQLite` `Docker` `Obsidian` `pytest` `mypy` `Ruff` ／ 状態：開発中（作業管理とAI間の引き継ぎまで完了。記憶検索は評価中、音声は準備段階）

## 目的：AIに任せると起きる事故を、3つの約束で防ぐ

AIに作業を任せると、二重実行、無断の送信や削除、もっともらしい誤答が起こりえます。そこで、次の3つを守ることを設計の条件にしています。

1. 危険な操作は、本人の承認がなければ実行されない
2. 途中で止まっても、同じ操作を二度行わない
3. 記憶に根拠がなければ「分からない」と答える

## 承認必須：危険な操作は、本人が許可するまで動かない

どの操作に承認が要るかは、AIではなく[コードの一覧](src/jarvis/policy/broker.py)で決めています。

| 操作 | 扱い |
|---|---|
| 記憶を探す、下書きとして取り込む | 承認なしで実行 |
| 記憶を正式に登録する、忘れさせる、他のAIからの報告を採否する | **本人の承認が必須** |
| 外部への送信・公開、支払い、機器の操作 | **今の段階では無効**（有効にしても承認が必須） |
| 一覧にない操作 | 拒否 |

承認は、許可した内容と少しでも違う操作には使えません。1回使うか、期限（標準で10分）が過ぎると失効します。

## 数字で見る現在地

| 確認したこと | 結果 |
|---|---|
| 自動テスト | 371件合格、18件スキップ（2026-12-27に実行。音声や検索のモデル、Dockerの準備がない状態） |
| 記憶検索：自作の練習問題 | 30/32問、誤った断定 0件 |
| 記憶検索：未見の問題（1回目） | 3/44問、誤った断定 0件 |
| 記憶検索：未見の問題（6回目） | 28/34問（基準29問）、誤った断定 0件、非公開メモの漏れ 0件 |
| 音声で定型の一言が返るまで | 中央値 4.17秒 → 2.88〜3.18秒（音声ファイルでの計測）。答えの内容が聞こえるまでは7〜12秒と推定 |

未見の問題は毎回作り直しています。問題が違うため、1回目と6回目の差をそのまま改善幅とは言えません。

## 構成：依頼が実行されるまで

```mermaid
flowchart LR
  U[本人] -->|依頼| J[作業の管理<br>SQLite]
  J --> P{危険な操作か}
  P -->|いいえ| T[実行]
  P -->|はい| A[本人の承認<br>1回限り]
  A --> T
  T --> V[結果の検証<br>Dockerで隔離]
  J --> L[(監査記録)]
  M[(承認済みの記憶<br>Obsidian)] -->|根拠つきで検索| J
```

| 部品 | 役割 |
|---|---|
| [`policy`](src/jarvis/policy) | 操作の危険度の判定と、本人の承認 |
| [`jobs`](src/jarvis/jobs) | 作業の台帳。停止後の再開と、二重実行の防止 |
| [`memory`](src/jarvis/memory) | 記憶の登録、根拠つきの検索、その評価 |
| [`agents`](src/jarvis/agents) | 他のAIへの引き継ぎと、報告の再検証 |
| [`security`](src/jarvis/security)、[`storage`](src/jarvis/storage) | 秘密情報の検出、暗号化した控えと復元、監査記録 |
| [`voice`](src/jarvis/voice) | PC内での音声認識と音声合成（準備段階） |

## 約束を守るための4つの設計

- **実行する前に記録する**：操作の直前に台帳へ書きます。停止後は台帳を見て、再実行、照会、人の確認のどれにするかを決めます（[ADR-0001](docs/decisions/ADR-0001-m2-durable-jobs-sqlite.md)）。
- **承認を使い回せなくする**：承認は特定の操作の内容に結びつき、1回で失効します。署名の鍵はWindowsの保護機能で暗号化しています。
- **AIの報告をそのまま信じない**：AIが「テスト合格」と報告しても、別の隔離環境で実行し直して確かめます（[ADR-0002](docs/decisions/ADR-0002-owner-authority-and-test-isolation.md)）。
- **評価用の問題は一度しか使わない**：結果を見てから調整した問題は、合格判定には使いません（[評価のまとめ](docs/RECALL_EVALUATION_JP.md)）。

## 自分の思い込みが外れた2つの場面

- **安全だという主張が誤っていた**：「AIが変更したコードは実行しない」と説明していましたが、レビューで抜け道が見つかりました。誤りを設計記録に残し、隔離環境での実行に改めました。
- **練習問題への過剰な適応**：手元の点数だけを見ていれば、使えない検索を完成と判断していました。

## 自分のPCで確かめる

Python 3.12以上が必要です。Windowsで使っています。導入後のテストとデモは、外部サービスにつながずに動きます。

```powershell
python -m venv .venv
.venv\Scripts\python -m pip install -e ".[dev]"
.venv\Scripts\python -m pytest -q
$env:PYTHONPATH = "src"
.venv\Scripts\python -m jarvis.demo --root var/demo
```

デモでは、取り込み、承認、検索、秘密情報の拒否、暗号化バックアップと復元、忘却を順に確認できます。

## まだできていないこと

- 記憶検索は合格基準に届いていません。
- 日常利用での効果は測っていません。1台のPCで1人が使う前提です。
- 同じPCアカウントで動く悪意あるプログラムを、完全には防げません。

## 担当とAIの利用

個人開発です。開発の途中で分岐し、声で使う形に一から作り直したものが [METATORON](https://github.com/shoma-hasegawa-jun/METATORON) です。設計の土台は MERCEDES です（非公開）。目的、開発の順番、導入するもの、各段階の承認は本人が判断しました。実装には Claude Code、レビューには Codex を使っています。

## 詳しい資料

[全体仕様（英語）](docs/JARVIS_MASTER_SPEC.md) ／ [記憶検索の評価](docs/RECALL_EVALUATION_JP.md) ／ [音声の設計と計測](docs/decisions/ADR-0004-m5-voice-preparation.md)

このリポジトリは公開用に作り直したものです。個人のメモや利用履歴に触れる資料と、それまでの変更履歴は含めていません。そのため、コードや設計資料が参照する一部の文書は見つかりません。

## 音声のクレジット

VOICEVOX:猫使ビィ ／ VOICEVOX:Voidoll(CV:丹下桜)（利用条件は [voices.json](config/voices.json)）。音声そのものは含めていません。

---

**English summary** — A local-first personal assistant core built so that the human keeps the final say: single-use approvals bound to an exact action, an execution ledger written before any side effect, sandboxed re-verification of AI-reported results, and recall that answers "unknown" without evidence. Recall scored 30/32 on self-made questions but only 3/44 on the first held-out set; the sixth, separate set reached 28/34 with zero false claims, one short of the pass mark, so that milestone remains open.
