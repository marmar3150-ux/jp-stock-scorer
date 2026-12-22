# 日本株「テクニカル定量スコアリング＆精度検証」システム (v1.2.1)

日本株スイングトレード向けに、テクニカル分析の純粋な期待値ベースによる短期・中期スコアリング（0〜100点 / S・A・B・Cランク）、**逆風キャップ付き実践ランク（`adjusted_rank`）**、**銘柄別の自動総評（ランク判定理由・柱別根拠）**、スタイルタグ分類、推奨TP/SLライン＆楽天証券iSPEED注文レシピ生成、SQLiteを用いた自動フォワード答え合わせ（中期建値ロック含む）・2年間ゼロ・ルックアヘッドバックテスト、27テーマ・業種別資金流入分析、およびイベント初動・PTS速報スキャン（`run_event_flash.py`）を一括実行するPythonシステムです。

## 主な特徴

- **客観的なテクニカル基本点 ＋ パターン加減点ハイブリッド ＋ 逆風キャップ付き実践ランク**:
  - ダウ理論、移動平均線（5/25/75/200日線）、ボリンジャーバンド、出来高の4本柱で100点満点の基本点を算出し、厳選したローソク足パターン（長下ヒゲ反発※下降転換除く・陽の包み足で加点／大陰線安値引け・長上ヒゲで減点）および厳格因果のダウ構造パターン（二番底・逆三尊ネックライン突破で加点／ダブルトップ・三尊警戒で減点）を外枠で適用します。
  - LLMを使わず確定ロジックで、Sランクの決め手・AランクでSに届かなかった理由（RR制限・逆風制限・伸び悩んだ柱・減点）と各柱の日本語根拠を毎回のレポート（ダッシュボード・CSV・通知）に自動付与します。
  - エントリースタイル（`DIP_BUY`: 押し目・安値拾い型 / `REVERSAL`: トレンド転換型 / `BREAKOUT`: 高値ブレイク型）は別軸のタグとして管理。
  - 旬セクター・地合いによる補正値（`option_bonus`）は基本点と分離して記録し、さらに強い逆風環境下では高値掴みを避けるために実践ランク（`adjusted_rank`）を自動制限します（`config/scoring_params.yaml` で設定可能）。
- **監視銘柄45件＋業種主要株＋27テーマ＆マクロ指標（計200銘柄）**:
  - 監視銘柄（`is_watchlist: true` の45銘柄）、日経225・TOPIX・グロース250・NYダウ・NASDAQ・SOX・VIX・米10年債・ドル円・日経先物、東証17業種ETF、27カスタムテーマ構成銘柄をカバー。
- **イベント初動・PTS速報レーン（`run_event_flash.py`）**:
  - 国策・機関声明や新テーマ報道を Tier1〜3 で検知し、関連ピュアプレー銘柄のPTS買い許容上限（終値 +7% / +5%）・T+2吹き値利確目標・Fast SLを出力。
- **楽天証券 iSPEED 注文レシピ自動生成**:
  - IFO注文、IFD（トレイリング）注文、リザーブ注文、板薄銘柄向けのアイスバーグ/スナイパー推奨バッジ、ギャップアップ見送り上限価格を出力。
- **ゼロ・ルックアヘッド検証（SQLite蓄積）**:
  - 判定翌日始値エントリー・同日TP/SL衝突時は保守的に損切り優先・ギャップ上限超過見送り除外で過去判定を自動採点。中期（MID）では終値 +4.5% 到達後の翌営業日以降に逆指値を +0.2% へ引き上げる因果的建値ロックを適用。
- **Phase 2a（JPX需給・決算スケジュール 観測モード）**:
  - JPX公式の無料公開データ（全銘柄信用残 `mtall.pdf`・日々公表 `mtdaily.xlsx`・機関空売り残高 `Short_Positions.xls`・決算予定日 `kessan*.xlsx`）を自動取得・SQLite蓄積し、ダッシュボード上に参考マーク・詳細メモを表示（現行スコア・ランク・通知メールには非反映）。

## クイックスタート

```bash
# 依存パッケージのインストール（開発テスト含む）
pip install -e ".[dev]"

# ユニットテスト（ゼロ・ルックアヘッド検証含む）
pytest -v tests/

# 日次分析＋過去ログの自動答え合わせ＋HTML/CSV/通知出力
python3 run_daily.py --refresh

# イベント初動・PTS速報スキャン（過去3日分）
python3 run_event_flash.py --days-back 3

# 2年間ウォークフォワード・バックテスト実行
python3 run_backtest.py --refresh
```

### 主な出力ファイル

- `data/stock_system.db`: SQLiteデータベース（価格・テーマ資金流・判定ログ・検証結果）
- `outputs/latest_dashboard.html` / `outputs/history/dashboard_YYYY-MM-DD.html`: スマホ対応HTMLダッシュボード
- `outputs/signals_latest.csv`: 全分析銘柄の最新スコア・実践ランク・TP/SL・楽天注文レシピCSV
- `outputs/sector_flows_latest.csv`: 27テーマ＆業種ETF資金流入スコアCSV
- `outputs/backtest_summary.csv`: 2年間バックテストのランク別・スタイル別・環境オプション別集計CSV
- `outputs/event_flash_latest.json`: イベント初動・PTS速報スキャン結果JSON
- `outputs/push_notification_preview.txt`: Discord/Slack配信用サマリー

## カスタマイズ方法（GitHub Web/スマホからも編集可能）

リポジトリ上で以下のYAMLファイルを直接編集して `main` にコミットすると、自動で再検証・ダッシュボード再配信が走ります。

- `config/universe.yaml`: 監視銘柄・日本株ユニバース・マクロ指標・業種ETFの追加/編集
- `config/themes.yaml`: カスタムテーマ（現在27テーマ）およびイベントカタリスト定義の編集
- `config/scoring_params.yaml`: 短期/中期の配点バランス、ランク閾値・逆風キャップ・RR比ガードレール、ATR損切り/利確係数、建値ロック、地合いレジーム閾値の調整（変更時は `config_snapshots` テーブルへ設定ハッシュを自動保存）

## PC起動不要のスマホ自動運用（GitHub Actions + GitHub Pages）

- **公開スマホダッシュボードURL**: https://marmar3150-ux.github.io/jp-stock-scorer/

[`.github/workflows/scheduled_report.yml`](.github/workflows/scheduled_report.yml) により、平日日本時間 **1日4回** 自動実行し、GitHub Pages へのダッシュボード公開（および設定時は Gmail / Discord / Slack への自動通知）を行います。

- **07:37 JST**: 米国引け後・寄り前ブリーフィング
- **12:12 JST**: 前場折り返し速報
- **16:17 JST**: 大引け確定・答え合わせ＆DB記録
- **20:07 JST**: 夜間PTS・国策/機関声明イベント速報スキャン＋最新日足更新

### スマホでの使い方（アプリ化）
- **iPhone (Safari)**: https://marmar3150-ux.github.io/jp-stock-scorer/ を開き、共有ボタン（□↑）→ **「ホーム画面に追加」**
- **Android (Chrome)**: 同URLを開き、右上メニュー（︙）→ **「ホーム画面に追加」**（またはアプリをインストール）

### （任意）Gmail 自動通知（Discord不要）の設定手順
Discord を使わなくても、Google アカウントの「アプリパスワード」を使って 1日4回メールでダッシュボードURLと上位銘柄を自動受信できます。
1. Google アカウントの **セキュリティ → 2段階認証プロセス → アプリパスワード** で「メール用」などの名前を付けて 16桁のアプリパスワードを発行します。
2. GitHub リポジトリの **Settings → Secrets and variables → Actions → New repository secret** を開き、以下を登録します。
   - `GMAIL_ADDRESS`: 送信元に使うご自身の Gmail アドレス
   - `GMAIL_APP_PASSWORD`: 発行した 16桁のアプリパスワード
   - `GMAIL_TO_ADDRESS`: （任意）受信先を変えたい場合のみ指定（未設定時は `GMAIL_ADDRESS` 宛てに送信）
   - `DASHBOARD_URL`: （任意）未設定時は自動で `https://marmar3150-ux.github.io/jp-stock-scorer/` を付与
   - `PORTFOLIO_JSON`: （任意・完全非公開）ダッシュボード「💼 仮想PF・推奨売買」の **JSON書出** でコピーした内容を登録すると、定時通知（07:37 / 12:12 / 16:17 JST）に **保有株の売り・SL調整アラート**・**銘柄入れ替え提案（案1：枠逼迫時）**・**残高ブレーキ・株数反映の推奨買い** がまとめて届きます（緊急売り時は `🚨【要対応・売りアラート】`、入替提案時は `🔄【銘柄入替提案】` を件名に付与）。暗号化Secretのため、公開GitHub Pagesや他人からは一切閲覧できません。

### （任意）Discord / Slack プッシュ通知を後から有効にする手順
1. Discord（サーバー設定 → 連携サービス → ウェブフック）または Slack で Incoming Webhook URL を発行します。
2. GitHub リポジトリの **Settings → Secrets and variables → Actions → New repository secret** を開きます。
3. Name に `DISCORD_WEBHOOK_URL`（または `SLACK_WEBHOOK_URL`）、Secret に発行した URL を登録します。必要に応じて `DASHBOARD_URL` に `https://marmar3150-ux.github.io/jp-stock-scorer/` を登録すると通知文にリンクが付与されます。

Windowsローカル環境で手動一括実行する場合は `scripts/run_daily.bat` を利用してください。
