import pandas as pd


class MedicineRanking:

    def __init__(self):

        self.reviews = pd.read_csv(
            "data/interactions/drugsComTrain.csv"
        )

        self.details = pd.read_csv(
            "data/side_effects/Medicine_Detail.csv"
        )

        # Clean names
        self.reviews["drugName"] = (
            self.reviews["drugName"]
            .astype(str)
            .str.lower()
            .str.strip()
        )

        self.details["Medicine Name"] = (
            self.details["Medicine Name"]
            .astype(str)
            .str.lower()
            .str.strip()
        )

    def recommend(self, condition):

        # Filter reviews by condition
        df = self.reviews[
            self.reviews["condition"]
            .astype(str)
            .str.contains(condition, case=False, na=False)
        ].copy()

        if df.empty:
            return pd.DataFrame()

        # Aggregate scores
        ranking = (
            df.groupby("drugName")
            .agg(
                avg_rating=("rating", "mean"),
                useful=("usefulCount", "mean"),
                reviews=("drugName", "count"),
            )
            .reset_index()
        )

        # Normalize scores
        ranking["rating_score"] = (
            ranking["avg_rating"] / 10
        )

        max_useful = max(
            ranking["useful"].max(),
            1
        )

        ranking["useful_score"] = (
            ranking["useful"] / max_useful
        )

        max_reviews = max(
            ranking["reviews"].max(),
            1
        )

        ranking["review_score"] = (
            ranking["reviews"] / max_reviews
        )

        # Final score
        ranking["AI Score"] = (
            0.5 * ranking["rating_score"]
            + 0.3 * ranking["useful_score"]
            + 0.2 * ranking["review_score"]
        )

        ranking = ranking.sort_values(
            "AI Score",
            ascending=False
        )

        # Join with medicine details
        result = ranking.merge(
            self.details,
            left_on="drugName",
            right_on="Medicine Name",
            how="left"
        )

        return result.head(5)