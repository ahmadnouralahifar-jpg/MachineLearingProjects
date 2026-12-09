
from sklearn.feature_extraction.text import TfidfVectorizer

corpus = [
    "خداوند صابران را دوست دارد",
    "خداوند عدالت را دوست دارد",
    "صابران در برابر مشکلات مقاومت می کنند"
]

# ساخت ابزار TF-IDF
vectorizer = TfidfVectorizer()

# تبدیل اسناد به بردارهای عددی
X = vectorizer.fit_transform(corpus)

# نمایش کلمات
print("Words:")
print(vectorizer.get_feature_names_out())

# نمایش بردارهای عددی
print("TF-IDF Matrix:")
print(X.toarray())
