# Fiche du modèle

**Modèle final :** Random Forest optimisé  
**Critère principal de sélection :** ROC-AUC  
**ROC-AUC finale sur Test_20 :** 0,895  
**Accuracy finale :** 0,790  
**Seuil de classification :** 0,50  
**Nombre de prédicteurs bruts :** 23  

## Cible

La cible représente une mesure construite de l'accessibilité structurelle/potentielle aux soins. Elle ne correspond pas directement à un diagnostic clinique ni à une utilisation effective observée pour tous les ménages.

## Principaux facteurs prédictifs

- Longitude et latitude ;
- Commune et zone de résidence ;
- Type de toilettes ;
- Régularité de l'accès à l'eau potable ;
- Revenu mensuel du ménage ;
- Dépenses d'éducation.

## Limites

- Forte composante spatiale ;
- Validité prioritaire dans le contexte de Kinshasa ;
- Importance prédictive non équivalente à causalité ;
- Validation externe nécessaire avant utilisation dans un autre territoire.
