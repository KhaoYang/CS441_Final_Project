"""One clear experiment: fixed rules, logistic regression and random forest."""
import json
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, ndcg_score
from campusmatch import fit_preprocessing,pair_features,manual_utility,rank_offers,utility_features
from scipy.special import expit

ROOT=Path(__file__).resolve().parent
LABELS={'rules':'Preference-weighted rules','logistic':'Logistic regression','forest':'Random forest'}


def matrix(pairs,profiles,listings,pre):
    students=profiles.set_index('student_id').to_dict('index')
    items=listings.set_index('listing_id').to_dict('index')
    x=[];y=[];raw=[]
    for row in pairs[pairs.label_a.notna()].to_dict('records'):
        student=students[row['student_id']];a=items[row['apartment_a_id']];b=items[row['apartment_b_id']]
        x.append(pair_features(student,a,b,pre));y.append(int(row['label_a']))
        raw.append(manual_utility(student,a,pre)-manual_utility(student,b,pre))
    return np.asarray(x),np.asarray(y),expit(raw)


def predict(model,x):
    return (model.predict_proba(x)[:,1]+1-model.predict_proba(-x)[:,1])/2


def ranking_results(name,model,profiles,listings,slates,pre):
    lookup=listings.set_index('listing_id');rows=[]
    for profile in profiles.to_dict('records'):
        slate=slates[slates.student_id.eq(profile['student_id'])]
        options=lookup.loc[slate.listing_id].reset_index()
        ranked=rank_offers(name,model,profile,options,pre)
        score={row['listing_id']:len(ranked)-i for i,row in enumerate(ranked)}
        relevance=slate.relevance.to_numpy()[None,:]
        predicted=np.array([score[i] for i in slate.listing_id])[None,:]
        rows.append(dict(student_id=profile['student_id'],model=name,ndcg_at_5=float(ndcg_score(relevance,predicted,k=5))))
    return rows


def train():
    out=ROOT/'results';out.mkdir(exist_ok=True)
    if (out/'test_results.csv').exists():
        raise FileExistsError('Final results are frozen. Reproduce in a fresh copy instead of overwriting a test run.')
    protocol=json.loads((ROOT/'protocol.json').read_text())
    profiles=pd.read_csv(ROOT/'data/student_profiles.csv');listings=pd.read_csv(ROOT/'data/listings.csv')
    pairs=pd.read_csv(ROOT/'data/comparison_responses.csv')
    pre=fit_preprocessing(listings)
    x,y,_=matrix(pairs[pairs.split.eq('train')],profiles,listings,pre)
    xv,yv,pv=matrix(pairs[pairs.split.eq('val')],profiles,listings,pre)
    augmented=np.concatenate([x,-x]);labels=np.r_[y,1-y]
    grid=[];models={'rules':None};settings={}
    for c in protocol['logistic_C']:
        candidate=make_pipeline(StandardScaler(with_mean=False),LogisticRegression(C=c,fit_intercept=False,max_iter=2000))
        candidate.fit(augmented,labels)
        accuracy=float(accuracy_score(yv,predict(candidate,xv)>=.5))
        grid.append(dict(model='logistic',parameters=json.dumps({'C':c}),validation_accuracy=accuracy))
        if 'logistic' not in models or accuracy>settings['logistic']['validation_accuracy']:
            models['logistic']=candidate;settings['logistic']=grid[-1]
    forest=protocol['random_forest']
    for depth in forest['max_depth']:
        for leaf in forest['min_samples_leaf']:
            candidate=RandomForestClassifier(n_estimators=forest['n_estimators'],max_depth=depth,min_samples_leaf=leaf,random_state=protocol['seed'],n_jobs=2)
            candidate.fit(augmented,labels)
            accuracy=float(accuracy_score(yv,predict(candidate,xv)>=.5))
            grid.append(dict(model='forest',parameters=json.dumps({'n_estimators':200,'max_depth':depth,'min_samples_leaf':leaf}),validation_accuracy=accuracy))
            if 'forest' not in models or accuracy>settings['forest']['validation_accuracy']:
                models['forest']=candidate;settings['forest']=grid[-1]
    pd.DataFrame(grid).to_csv(out/'validation_grid.csv',index=False)
    selected=max(['logistic','forest'],key=lambda name:settings[name]['validation_accuracy'])
    selected_record=dict(selected_model=selected,chosen_settings=settings,rule_validation_accuracy=float(accuracy_score(yv,pv>=.5)),
                         selection_rule=protocol['selection'],frozen_before_final_test=True)
    (out/'selection.json').write_text(json.dumps(selected_record,indent=2))
    feature_names=list(utility_features(profiles.iloc[0].to_dict(),listings.iloc[0].to_dict(),pre))
    bundle=dict(models=models,selected_model=selected,preprocessing=pre,feature_names=feature_names,study=protocol['study'])
    (ROOT/'models').mkdir(exist_ok=True);joblib.dump(bundle,ROOT/'models/campusmatch.joblib',compress=3)
    # All model settings are frozen above. Only now evaluate final held-out labels.
    test=pairs[pairs.split.eq('test')];xt,yt,pt=matrix(test,profiles,listings,pre)
    test_students=profiles[profiles.split.eq('test')]
    slates=pd.read_csv(ROOT/'data/ranking_responses.csv');results=[];rank_rows=[];prediction_rows=[]
    valid=test[test.label_a.notna()].reset_index(drop=True)
    for name in ['rules','logistic','forest']:
        probabilities=pt if name=='rules' else predict(models[name],xt)
        ranking=ranking_results(name,models[name],test_students,listings,slates,pre);rank_rows.extend(ranking)
        correct=(probabilities>=.5)==yt
        results.append(dict(model=name,method=LABELS[name],validation_accuracy=selected_record['rule_validation_accuracy'] if name=='rules' else settings[name]['validation_accuracy'],
                            test_accuracy=float(correct.mean()),correct=int(correct.sum()),test_binary_comparisons=len(yt),
                            ndcg_at_5=float(np.mean([r['ndcg_at_5'] for r in ranking])),selected_for_app=name==selected))
        for row,p,ok in zip(valid.to_dict('records'),probabilities,correct):
            prediction_rows.append(dict(comparison_id=row['comparison_id'],student_id=row['student_id'],model=name,actual_choice=row['choice'],probability_a=float(p),predicted_choice='A' if p>=.5 else 'B',correct=bool(ok)))
    frame=pd.DataFrame(results);frame.to_csv(out/'test_results.csv',index=False)
    pd.DataFrame(rank_rows).to_csv(out/'test_ranking_per_profile.csv',index=False)
    pd.DataFrame(prediction_rows).to_csv(out/'test_predictions.csv',index=False)
    counts=profiles.groupby('split').agg(profiles=('student_id','size'))
    for split in counts.index:
        counts.loc[split,'comparison_responses']=int(pairs.split.eq(split).sum())
        counts.loc[split,'binary_comparisons']=int((pairs.split.eq(split)&pairs.label_a.notna()).sum())
    counts=counts.astype(int);counts.to_csv(out/'split_counts.csv')
    (out/'training_summary.json').write_text(json.dumps(dict(features=len(feature_names),original_training_binary_pairs=len(y),mirrored_training_rows=len(labels),
        selected_model=selected,labels_origin='generated preference responses',human_cohort_recruited=0,
        test_students=len(test_students),scope='Performance under the fixed generator; not measured real-student accuracy'),indent=2))
    fig,axes=plt.subplots(1,2,figsize=(9,3.3));colors=['#9aabba','#537a9a','#14877e']
    for ax,key,title in zip(axes,['test_accuracy','ndcg_at_5'],['Held-out comparison accuracy','Held-out ranking NDCG@5']):
        bars=ax.bar(['Rules','Logistic','Forest'],frame[key],color=colors,width=.57)
        ax.set_ylim(0,1);ax.set_title(title,fontsize=11);ax.grid(axis='y',alpha=.15);ax.set_axisbelow(True)
        ax.spines[['top','right']].set_visible(False)
        for bar,value in zip(bars,frame[key]):ax.text(bar.get_x()+bar.get_width()/2,value+.02,f'{value:.3f}',ha='center',fontsize=9)
    fig.tight_layout();fig.savefig(out/'model_comparison.png',dpi=180,bbox_inches='tight');plt.close(fig)
    print(frame.to_string(index=False));print('\nSelected by validation:',selected)


if __name__=='__main__':train()
