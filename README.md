# PropFormer

A local, prop-firm-rule-aware trading system for crypto perpetual futures. A multi-asset transformer predicts the outcome of the exact stop/take-profit trade structure the bot executes. A risk core keeps every decision inside your prop firm's daily-loss and max-loss rules.

Architecture and module specification: [`docs/DESIGN.md`](docs/DESIGN.md).

> Work in progress. Full setup and usage instructions are being added in this pull request.

**Risk warning:** no algorithm can guarantee passing a prop-firm challenge. Paper-trade first, verify your firm allows automated/API trading, and enter your firm's exact rules in `configs/firms/`.
