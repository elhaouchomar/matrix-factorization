import matplotlib.pyplot as plt
import streamlit as st

from utils import plots
from utils import recommendation as rec

st.set_page_config(page_title="Movie Recommender", layout="wide")
st.title("Matrix Factorization Movie Recommender")
st.caption("SVD vs. Probabilistic Matrix Factorization on MovieLens 1M")


@st.cache_resource
def load_context():
    return rec.get_context()


def show(fig):
    st.pyplot(fig)
    plt.close(fig)


try:
    ctx = load_context()
except FileNotFoundError as error:
    st.error(str(error))
    st.stop()

raw = st.sidebar.text_input("User ID", value="1")
top_n = st.sidebar.slider("Recommendations per model", 5, 20, 10)

try:
    user_id = int(raw)
    rec.user_index(ctx, user_id)
except ValueError:
    st.error(
        f"'{raw}' is not a valid user ID. Enter an integer between "
        f"{int(ctx.user_ids.min())} and {int(ctx.user_ids.max())}."
    )
    st.stop()

st.subheader(f"User {user_id}")
st.markdown("**Top-rated movies**")
st.dataframe(rec.user_top_rated(user_id, 10), hide_index=True)

left, right = st.columns(2)
svd_recs = rec.generate_recommendations(user_id, "svd", top_n)
pmf_recs = rec.generate_recommendations(user_id, "pmf", top_n)
left.markdown("**SVD recommendations**")
left.dataframe(svd_recs, hide_index=True)
right.markdown("**PMF recommendations**")
right.dataframe(pmf_recs, hide_index=True)

st.markdown("**SVD vs. PMF predictions**")
show(plots.plot_user_comparison(user_id, rec.compare_models(user_id, top_n)))
