"""The master predictor: one engine, one set of skills per market.

``features``  what is measured from a price history (shared by training and serving)
``model``     how a fitted market turns features into a distribution
``training``  fitting, walk-forward scoring and the evidence behind every skill
``engine``    the registered forecaster and the plain-language verdict
``ranking``   which stocks are stronger than their peers
"""
