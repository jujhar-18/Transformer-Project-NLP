"""Member 2: Streamlit complaint classification demo."""
import streamlit as st
from predict import predict_with_resolution

st.set_page_config(page_title="Complaint Assistant", page_icon="💬", layout="centered")
st.title("Intelligent Complaint Assistant")
st.write("Describe the issue. The model will suggest a category and the team that can help.")
text=st.text_area("Customer complaint",height=180,placeholder="For example: I was charged twice for the same order...")
if st.button("Classify complaint",type="primary",use_container_width=True):
    if not text.strip(): st.warning("Please enter a complaint first.")
    else:
        try:
            with st.spinner("Analyzing complaint..."):
                result=predict_with_resolution(text)
            st.subheader("Predicted category")
            st.write(result["category"].replace("_"," ").title())
            st.progress(result["confidence"],text=f"Model confidence: {result['confidence']:.1%}")
            st.subheader("Recommended next step")
            rec=result["recommendation"]
            st.write(f"**Department:** {rec['department']}")
            st.write(rec["resolution"])
            with st.expander("Other possible categories"):
                for label,score in sorted(result["probabilities"].items(),key=lambda x:x[1],reverse=True)[:3]:
                    st.write(f"{label.replace('_',' ').title()}: {score:.1%}")
        except FileNotFoundError:
            st.error("The trained model is missing. Complete training and place its model folder beside app.py.")
        except Exception as exc:
            st.error(f"Could not classify this complaint: {exc}")
st.caption("Demonstration only. Do not include passwords, card numbers, or other sensitive information.")
