# TXO 低隱波買跨式回測
規則見 `SPEC.md`，結果見 `reports/report.html`。只做研究，不接下單。

    pip install -r requirements.txt
    python -m txo.download          # FinMind，可續傳；可用環境變數 FINMIND_TOKEN 提高額度
    python -m txo.data              # 清理
    python -m pytest -n 4
    python -m txo.research dev      # 開發＋驗證，不載入最終測試資料
    python -m txo.research final    # 最終測試，只能跑一次（reports/FINAL_RUN.json）
    python -m txo.report
