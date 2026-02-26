from flask import Flask, request, render_template
import numpy as np
import pandas as pd
import pickle
import shap
from feature import FeatureExtraction
import warnings
warnings.filterwarnings('ignore')

with open("pickle/model.pkl","rb") as file:
    gbc = pickle.load(file)

app = Flask(__name__)

feature_names = [
    'UsingIp', 'longUrl', 'shortUrl', 'symbol', 'redirecting', 'prefixSuffix', 'SubDomains', 'Hppts',
    'DomainRegLen', 'Favicon', 'NonStdPort', 'HTTPSDomainURL', 'RequestURL', 'AnchorURL',
    'LinksInScriptTags', 'ServerFormHandler', 'InfoEmail', 'AbnormalURL', 'WebsiteForwarding',
    'StatusBarCust', 'DisableRightClick', 'UsingPopupWindow', 'IframeRedirection', 'AgeofDomain',
    'DNSRecording', 'WebsiteTraffic', 'PageRank', 'GoogleIndex', 'LinksPointingToPage', 'StatsReport'
]

explainer = shap.TreeExplainer(gbc)

@app.route("/", methods=["GET", "POST"])
def index():
    if request.method == "POST":
        url = request.form["url"]
        obj = FeatureExtraction(url)
        x = np.array(obj.getFeaturesList()).reshape(1, -1)
        x_df = pd.DataFrame(x, columns=feature_names)

        y_pro_phishing = gbc.predict_proba(x)[0,0] 
        y_pro_non_phishing = gbc.predict_proba(x)[0,1]  

        shap_values = explainer.shap_values(x_df)

        if isinstance(shap_values, list) and len(shap_values) == 2:
            unsafe_contrib = shap_values[1][0]  
        else:
            unsafe_contrib = shap_values[0]  

      
        top_features_idx = np.argsort(unsafe_contrib)[-5:][::-1]
        explanation = []
        for i in top_features_idx:
            contribution = unsafe_contrib[i]
            if contribution > 0:
                explanation.append(f"{feature_names[i]} is suspicious (contributes {contribution:.2f})")
            else:
                explanation.append(f"{feature_names[i]} reduces risk (contributes {contribution:.2f})")

        return render_template(
            "index.html",
            xx=round(y_pro_non_phishing,2),
            url=url,
            explanation=explanation
        )

    return render_template("index.html", xx=-1, explanation=[])

if __name__ == "__main__":
    app.run(debug=True)