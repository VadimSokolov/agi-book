GAN, AE GAN and VAE GAN versus GBC (Nick Polson, November 2026)

gan_gbc_deck.tex / .pdf   Beamer deck, 29 slides (now with WGAN). Compile with pdflatex from this folder (figures in figures/).

code/
  exp.py     single seed run at y0 = 2; produces qmap.pdf (learned GBC quantile map vs exact)
  exp2.py    main comparison. Usage: python3 exp2.py gbc:0 gbc:1 gan:0 ...  (method:seed jobs)
             GBC 6000 steps, conditional GAN 6000 steps, same 3 x 64 ReLU network.
             Writes results/res_<method>_<seed>.json (KS, W1, mass above zero at y0 = 0.5, 1, 2, 3; SBC ranks)
  exp2L.py   same as exp2.py but GBC at 18000 steps (equal wall clock to the GAN); writes res_gbcL_<seed>.json
  plot2.py   summary table (summary.json) and the figures ks_seeds.pdf, sbc.pdf, bimodal_seeds.pdf

Model: theta ~ N(0,1), y | theta ~ N(theta^2, 0.25). Exact posterior on a 4000 point grid.
Runs were single threaded CPU, PyTorch 2.15, five seeds per method.

Headline (means over five seeds):
  KS at y0 = 0.5, 1, 2, 3:  GBC 18000 steps 0.023 0.029 0.040 0.060;  conditional GAN 0.047 0.056 0.138 0.191
  SBC chi square (19 expected): GBC 48, conditional GAN 266
  The GAN finds both modes but makes each one far too narrow (overconfident posteriors).

Possible next steps: WGAN GP baseline, longer GAN training, multivariate theta via Knothe Rosenblatt GBC.
