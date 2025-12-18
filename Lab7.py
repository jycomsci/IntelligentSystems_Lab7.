import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.neighbors import NearestNeighbors
from tkinter import *
from tkinter import messagebox

MAX_SEARCH_MOVIES = 3

# Load data
movies_df = pd.read_csv(r"C:\Users\Jylishcia\Downloads\school\CS Electives\Laboratory\6\movies.csv")
ratings_df = pd.read_csv(r"C:\Users\Jylishcia\Downloads\school\CS Electives\Laboratory\6\ratings.csv")

# Clean movies
movies_df = movies_df.drop_duplicates(subset="title")
movies_df = movies_df[movies_df["genres"] != "(no genres listed)"]
movies_df["year"] = movies_df["title"].str.extract(r"\((\d{4})\)")
movies_df["title"] = movies_df["title"].str.replace(r"\s*\(\d{4}\)", "", regex=True).str.strip()

# Ratings
grouped_ratings = ratings_df.groupby("movieId")["rating"].agg(["mean", "count"])
movies_df["rating"] = movies_df["movieId"].map(lambda x: round(grouped_ratings["mean"].get(x, 0), 2))
movies_df["rates"] = movies_df["movieId"].map(lambda x: grouped_ratings["count"].get(x, 0))

# Content setup - boost genres while keeping titles
movies_df["content"] = (movies_df["genres"] + " ") * 3 + movies_df["title"]
tfidf = TfidfVectorizer(stop_words="english")
tfidf_matrix = tfidf.fit_transform(movies_df["content"])
knn = NearestNeighbors(metric="cosine", algorithm="brute", n_neighbors=20)
knn.fit(tfidf_matrix)

# Users
users = {}
current_user = None

# Helper to remove repeated franchises
def remove_duplicate_franchise(df):
    seen_prefixes = set()
    filtered = []
    for _, row in df.iterrows():
        prefix = row["title"].split(':')[0].strip().lower()
        if prefix not in seen_prefixes:
            filtered.append(row)
            seen_prefixes.add(prefix)
    return pd.DataFrame(filtered)

# Content-based
def content_based_recommend(base_movies, selected_genres=None, top_n=20):
    if not base_movies:
        return pd.DataFrame()

    index_map = {movies_df["title"].iloc[i].lower(): i for i in range(len(movies_df))}
    combined_recs = pd.DataFrame()

    for movie_title in base_movies:
        title_lower = movie_title.lower()
        if title_lower not in index_map:
            continue
        idx = index_map[title_lower]
        distances, indices_knn = knn.kneighbors(tfidf_matrix[idx], n_neighbors=top_n + 1)

        for i, dist in zip(indices_knn[0][1:], distances[0][1:]):
            movie = movies_df.iloc[i].copy()
            movie["similarity"] = 1 - dist
            combined_recs = pd.concat([combined_recs, pd.DataFrame([movie])])

    combined_recs = remove_duplicate_franchise(combined_recs).drop_duplicates(subset="movieId")

    if selected_genres:
        combined_recs = combined_recs[
            combined_recs["genres"].apply(lambda g: any(genre in g.split('|') for genre in selected_genres))
        ]

    return combined_recs.sort_values("rating", ascending=False).head(top_n)

# Collaborative
def collaborative_recommend(top_n=20):
    if current_user is None or not users[current_user]["liked"]:
        return pd.DataFrame()

    liked_movies = users[current_user]["liked"]
    disliked_movies = users[current_user]["disliked"]

    liked_genres = set()
    for mid in liked_movies:
        row = movies_df[movies_df["movieId"] == mid]
        if len(row) > 0:
            liked_genres.update(row["genres"].iloc[0].split('|'))

    scored = []
    for _, row in movies_df.iterrows():
        if row["movieId"] in liked_movies or row["movieId"] in disliked_movies:
            continue
        overlap = len(liked_genres & set(row["genres"].split('|')))
        if overlap > 0:
            scored.append(row)

    if not scored:
        return pd.DataFrame()

    return pd.DataFrame(scored).sort_values("rating", ascending=False).head(top_n)[["movieId", "title", "year", "genres", "rating"]]

# Hybrid
def hybrid_recommend(base_movies=None, selected_genres=None, top_n=20):
    combined = pd.DataFrame()

    if base_movies:
        content_df = content_based_recommend(base_movies, selected_genres=selected_genres, top_n=top_n)
        combined = pd.concat([combined, content_df])

    collab_df = collaborative_recommend(top_n=top_n)
    combined = pd.concat([combined, collab_df])

    combined = remove_duplicate_franchise(combined).drop_duplicates(subset="movieId")
    return combined.sort_values("rating", ascending=False).head(top_n)

# User management
def add_user_and_open_main(username_entry, add_user_window):
    global current_user
    username = username_entry.get().strip()
    if not username:
        messagebox.showwarning("Invalid User", "Username cannot be empty.")
        return
    if username not in users:
        users[username] = {"liked": [], "disliked": []}
    current_user = username
    messagebox.showinfo("User Added", f"User '{current_user}' created.")
    add_user_window.destroy()
    open_main_gui() 

# --- GUI ---
class RecommenderGUI:
    def __init__(self, root):
        self.root = root
        self.root.title(f"Movie Recommender - User: {current_user}")

        # Search
        search_frame = Frame(root)
        search_frame.pack(pady=5, fill="x")
        Label(search_frame, text=f"Search Movie(s) (Max {MAX_SEARCH_MOVIES}):").pack(side=LEFT, padx=5)
        self.search_entry = Entry(search_frame, width=50)
        self.search_entry.pack(side=LEFT, padx=5)
        Button(search_frame, text="Search", command=self.search_movies).pack(side=LEFT, padx=5)

        # Genres
        self.genre_vars = {}
        genre_frame = Frame(root)
        genre_frame.pack(fill="x", padx=20)
        all_genres = sorted({g for gs in movies_df["genres"] for g in gs.split('|')})
        col = row = 0
        for g in all_genres:
            var = BooleanVar()
            cb = Checkbutton(genre_frame, text=g, variable=var)
            cb.grid(row=row, column=col, sticky="w")
            self.genre_vars[g] = var
            col += 1
            if col >= 6:
                col = 0
                row += 1

        # Buttons
        button_frame = Frame(root)
        button_frame.pack(pady=5, fill="x")
        Button(button_frame, text="Content-Based", command=self.show_content_recs).pack(side=LEFT, padx=5)
        Button(button_frame, text="Collaborative", command=self.show_collab_recs).pack(side=LEFT, padx=5)
        Button(button_frame, text="Hybrid", command=self.show_hybrid_recs).pack(side=LEFT, padx=5)
        Button(button_frame, text="Liked Movies", command=self.show_liked).pack(side=RIGHT, padx=5)
        Button(button_frame, text="Disliked Movies", command=self.show_disliked).pack(side=RIGHT, padx=5)

        self.result_frame = Frame(root)
        self.result_frame.pack(fill=BOTH, expand=True)

    def clear_results(self):
        for widget in self.result_frame.winfo_children():
            widget.destroy()

    def insert_movie(self, movie_row):
        mid = movie_row["movieId"]
        text = f"{movie_row['title']} | {movie_row['year']} | {movie_row['genres']} | {movie_row['rating']}"
        frame = Frame(self.result_frame)
        frame.pack(fill="x", pady=2)
        Label(frame, text=text, anchor="w").pack(side=LEFT, fill="x", expand=True)
        Button(frame, text="Like", command=lambda m=mid: self.like_movie(m)).pack(side=RIGHT, padx=2)
        Button(frame, text="Dislike", command=lambda m=mid: self.dislike_movie(m)).pack(side=RIGHT, padx=2)

    # Search shows 20 recommendations
    def search_movies(self):
        self.clear_results()
        query = self.search_entry.get().lower().strip()
        titles = [t.strip() for t in query.split(',') if t.strip()]
        if len(titles) > MAX_SEARCH_MOVIES:
            messagebox.showwarning("Too Many Movies", f"Only up to {MAX_SEARCH_MOVIES} movies allowed.")
            titles = titles[:MAX_SEARCH_MOVIES]
            self.search_entry.delete(0, END)
            self.search_entry.insert(0, ', '.join(titles))

        selected_genres = [g for g, var in self.genre_vars.items() if var.get()]
        recs = content_based_recommend(titles, selected_genres=selected_genres, top_n=20)
        if recs.empty:
            messagebox.showinfo("No Recommendations", "No recommendations found.")
            return
        for i in range(len(recs)):
            self.insert_movie(recs.iloc[i])

    def show_content_recs(self):
        self.clear_results()
        base_movies = self.get_base_movies()
        selected_genres = [g for g, var in self.genre_vars.items() if var.get()]
        recs = content_based_recommend(base_movies, selected_genres=selected_genres, top_n=20)
        if recs.empty:
            messagebox.showinfo("No Recommendations", "No content-based recommendations found.")
            return
        for i in range(len(recs)):
            self.insert_movie(recs.iloc[i])

    def show_collab_recs(self):
        self.clear_results()
        recs = collaborative_recommend(top_n=20)
        if recs.empty:
            messagebox.showinfo("No Recommendations", "Like some movies first!")
            return
        for i in range(len(recs)):
            self.insert_movie(recs.iloc[i])

    def show_hybrid_recs(self):
        self.clear_results()
        base_movies = self.get_base_movies()
        selected_genres = [g for g, var in self.genre_vars.items() if var.get()]
        recs = hybrid_recommend(base_movies=base_movies if base_movies else None,
                                selected_genres=selected_genres, top_n=20)
        if recs.empty:
            messagebox.showinfo("No Recommendations", "No hybrid recommendations found.")
            return
        for i in range(len(recs)):
            self.insert_movie(recs.iloc[i])

    # Likes / Dislikes
    def like_movie(self, mid):
        if current_user is None:
            messagebox.showwarning("No User", "Add a user first.")
            return
        if mid not in users[current_user]["liked"]:
            users[current_user]["liked"].append(mid)
        if mid in users[current_user]["disliked"]:
            users[current_user]["disliked"].remove(mid)
        messagebox.showinfo("Liked", f"{movies_df[movies_df['movieId']==mid]['title'].values[0]} liked by {current_user}")

    def dislike_movie(self, mid):
        if current_user is None:
            messagebox.showwarning("No User", "Add a user first.")
            return
        if mid not in users[current_user]["disliked"]:
            users[current_user]["disliked"].append(mid)
        if mid in users[current_user]["liked"]:
            users[current_user]["liked"].remove(mid)
        messagebox.showinfo("Disliked", f"{movies_df[movies_df['movieId']==mid]['title'].values[0]} disliked by {current_user}")

    def show_liked(self):
        self.clear_results()
        if current_user is None:
            messagebox.showwarning("No User", "Add a user first.")
            return
        recs = movies_df[movies_df["movieId"].isin(users[current_user]["liked"])]
        for i in range(len(recs)):
            self.insert_movie(recs.iloc[i])

    def show_disliked(self):
        self.clear_results()
        if current_user is None:
            messagebox.showwarning("No User", "Add a user first.")
            return
        recs = movies_df[movies_df["movieId"].isin(users[current_user]["disliked"])]
        for i in range(len(recs)):
            self.insert_movie(recs.iloc[i])

    def get_base_movies(self):
        query = self.search_entry.get().lower()
        titles = [t.strip() for t in query.split(',') if t.strip()]
        if len(titles) > MAX_SEARCH_MOVIES:
            titles = titles[:MAX_SEARCH_MOVIES]
        found = []
        for qt in titles:
            for i in range(len(movies_df)):
                if qt in movies_df["title"].iloc[i].lower():
                    found.append(movies_df["title"].iloc[i])
                    break
        return found

# Open GUI
def open_main_gui():
    main_root = Tk()
    app = RecommenderGUI(main_root)
    main_root.mainloop()

# Add user
def start_add_user_window():
    add_user_window = Tk()
    add_user_window.title("Add User")
    Label(add_user_window, text="Enter Username:").pack(padx=10, pady=10)
    username_entry = Entry(add_user_window, width=30)
    username_entry.pack(padx=10, pady=5)
    Button(add_user_window, text="Add User", command=lambda: add_user_and_open_main(username_entry, add_user_window)).pack(padx=10, pady=10)
    add_user_window.mainloop()

if __name__ == "__main__":
    start_add_user_window()
