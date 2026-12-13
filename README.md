# RL Experiments

強化學習視覺化與可獨立重跑的研究程式。前端是互動示範，研究結果以各實驗的執行器、種子和評估方法為準，兩者不共用程式碼。

## 前端
`frontend/` 是 Vercel 的靜態前端。Q-learning、SARSA、Expected SARSA 的訓練和圖表在瀏覽器執行；其他頁面包含雙表和風險預算的視覺化。這是既有部署的備份，不會自動替換原本的 Vercel 網站。

```bash
python3 -m http.server 8000 --directory frontend
```

瀏覽 `http://localhost:8000/` 或 `http://localhost:8000/sarsa.html`。若日後接到 Vercel，把專案 Root Directory 設為 `frontend`；不需要把研究程式或生成資料一起部署。

## 研究
- [QD-ACE](experiments/qd-ace/README.md)：樣本效率、遮罩、策略穩定性和控制組。包含[撤掉遮罩](experiments/qd-ace/Q_ONLY_REPORT.md)、[訊號交叉對照](experiments/qd-ace/signal-crossover/REPORT.md)、[30×30 延長預算](experiments/qd-ace/signal-crossover/EXTEND_REPORT.md)及摘要 CSV。
- [風險加權回放](experiments/risk-priority-replay/README.md)：C++，比較單表與雙表在同回放預算下的結果。
- [不切換探索](experiments/qd-no-switch/README.md)與[策略混合風險](experiments/qd-risk-mix/README.md)：JavaScript 測試，區分碰撞、首達和穩定路徑。

C++ 需要支援 C++17 和 OpenMP 的編譯器；圖表腳本使用 Python 的 NumPy、pandas、Matplotlib（中文字型選項見腳本）。各子目錄 README 提供依賴和指令。原始逐回合大型紀錄、產生圖表、可執行檔和本機設定不收進 Git；結果可用保留的程式、設定和種子重跑。策略的真實距離只做獨立評估，不提供給訓練。

- [原始 QD-Min 先導實驗](experiments/qd-min-pilot/README.md)：保留原公式與失敗案例；[首達條件的早期消融](experiments/archive/anti-loop/README.md)僅作歷史診斷，不是目前主方法。
