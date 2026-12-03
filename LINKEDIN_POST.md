I wanted to see how well a machine learning model could predict Indian gold prices using only past gold prices. No dollar rate, no news, no outside data at all.

Getting good data turned out to be the hardest part. The first site I tried only gave 365 days, and when I checked the numbers closely, they were just repeating the same pattern. So I went to the World Gold Council instead and pulled 10 years of daily MCX gold data in India, from December 2016 to December 2026.

Looking through those 10 years was pretty wild. 24K gold went from around Rs 2,840 per gram in late 2016 to Rs 12,455 per gram now, and even hit Rs 17,523 earlier this year. For most of the decade, price swings were pretty steady, and then 2026 got way more unpredictable.

When I started training models, I ran into a big issue right away. Because gold prices climbed more than 6 times over 10 years, models like Random Forest and XGBoost could not guess higher prices than what they saw during training. Once I changed the setup to predict the daily percentage move instead of the rupee price, everything started working properly.

I tested a bunch of models on recent data they had never seen before, including Random Forest, XGBoost, LightGBM, a PyTorch neural network, and plain Ridge regression. Funny enough, plain Ridge regression did the best out of all of them. It got the up or down direction right about 56 to 57 percent of the time, while the heavier models ended up chasing random daily noise.

I saved the full 10-year CSV and SQLite database, the charts, and the Python scripts on GitHub if anyone wants to play around with it: [Add your GitHub repo link here]

#Python #MachineLearning #DataAnalysis #GoldPrices #DataScience
