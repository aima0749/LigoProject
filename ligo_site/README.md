# LIGO Glitch Lab - results website (v2)

Static site, no build step. Open `index.html` in a browser. Light/dark follows your system and can be toggled (top right).

- `index.html`    page content (all text lives here)
- `css/style.css` design tokens (dark + light) at the top of the file
- `js/data.js`    numbers taken from runs/*.csv (regenerate with build_data.py)
- `js/charts.js`  small SVG chart library
- `js/demo.js`    hero console + interactive "try a glitch" demo (toy model, labelled as such)
- `js/main.js`    charts, leaderboard, heatmap, gallery, theme toggle
- `assets/figures/` PNGs copied from runs/figures

Hosting: drag this folder into Netlify Drop, or push to GitHub and enable Pages.
