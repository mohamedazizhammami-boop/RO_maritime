# Mettre le tableau de bord en ligne

Résultat : un lien à envoyer au professeur, qui s'ouvre à toute heure, sans rien installer.

- **La page d'accueil** (GitHub Pages) ne se met pas en veille. Elle rejoue la croisière et porte un bouton vers le tableau de bord.
- **Le tableau de bord** (Streamlit) calcule en direct avec Neo4j. Après 12 heures sans visite il se met en veille, et tout visiteur peut le réveiller d'un clic.
- **La base Neo4j** (Aura) est entretenue deux fois par jour, pour éviter sa mise en pause.

Trois comptes gratuits suffisent : Neo4j Aura, GitHub et Streamlit Community Cloud.

**Important.** Ne mettez en ligne que le dossier `dashboard_en_ligne`, jamais le projet complet. N'y ajoutez jamais de fichier `.env` : le mot de passe se tape seulement dans les cases « Secrets » de Streamlit et de GitHub.

## 1. La base Neo4j

1. Ouvrez <https://console.neo4j.io> et créez un compte.
2. Créez une instance **Free**. Une seule est permise par compte.
3. Téléchargez le fichier d'identifiants proposé. Le mot de passe n'est montré qu'une fois.
4. Attendez que l'instance soit démarrée. Laissez-la vide : le tableau de bord y charge la croisière tout seul.

## 2. Le code sur GitHub

1. Ouvrez <https://github.com/new>, donnez un nom au dépôt, choisissez **Public**, puis **Create repository**.
2. Cliquez sur **uploading an existing file**.
3. Faites glisser tout le **contenu** du dossier `dashboard_en_ligne` (pas le dossier lui-même), puis cliquez sur **Commit changes**.
4. Vérifiez que `streamlit_app.py` et les dossiers `.streamlit`, `.github` et `docs` sont visibles à la racine du dépôt. Sur Mac, les dossiers qui commencent par un point sont cachés : affichez-les avec Cmd + Maj + point.

## 3. Le tableau de bord sur Streamlit

1. Ouvrez <https://share.streamlit.io> et connectez-vous avec GitHub.
2. Cliquez sur **Create app**, puis sur **Yup, I have an app**.
3. Choisissez votre dépôt, la branche `main` et le fichier `streamlit_app.py`. Dans **App URL**, choisissez un nom simple et notez-le.
4. Ouvrez **Advanced settings**. Gardez Python 3.12. Dans **Secrets**, collez ces trois lignes avec les valeurs du fichier d'identifiants, entre guillemets :

```toml
NEO4J_URI = "neo4j+s://xxxxxxxx.databases.neo4j.io"
NEO4J_USERNAME = "..."
NEO4J_PASSWORD = "..."
```

5. Cliquez sur **Save**, puis sur **Deploy**. La première installation prend quelques minutes.
6. Ouvrez l'application. En haut de la barre de gauche, il faut lire **Neo4j connecté**.

Si vous lisez « Neo4j ne répond pas », vérifiez les secrets et que l'instance est démarrée, puis attendez une minute et rechargez. La cause exacte est écrite dans **Manage app**, en bas à droite, visible de vous seul.

## 4. L'entretien automatique de la base

1. Dans votre dépôt GitHub : **Settings**, puis **Secrets and variables**, puis **Actions**, puis **New repository secret**.
2. Créez trois secrets, un par un, cette fois **sans guillemets** : `NEO4J_URI`, `NEO4J_USERNAME`, `NEO4J_PASSWORD`.
3. Onglet **Actions**, puis **Maintien de la base Neo4j**, puis **Run workflow**. Une coche verte doit apparaître.

Ensuite tout est automatique. Si l'entretien échoue un jour, GitHub vous prévient par courriel et le message dit quoi faire.

## 5. La page d'accueil toujours ouverte

1. Dans votre dépôt : **Settings**, puis **Pages**.
2. Sous **Source**, choisissez **Deploy from a branch**. Choisissez la branche **main**, le dossier **/docs**, puis **Save**.
3. Après quelques minutes, le lien à envoyer au professeur est :

```
https://VOTRE-COMPTE.github.io/VOTRE-DEPOT/?app=NOM-DE-L-APP
```

`NOM-DE-L-APP` est le nom noté à l'étape 3, sans `.streamlit.app`. Ouvrez ce lien en navigation privée et essayez le bouton.

## Ce qui n'est pas garanti

- **Veille de Streamlit.** Elle existe sur toutes les applications gratuites. Le premier visiteur clique sur **Yes, get this app back up!** et attend le redémarrage. Des robots qui visitent l'application pour la garder éveillée circulent sur Internet ; les conditions d'utilisation de Streamlit interdisent l'accès par robot, donc ce dossier n'en contient pas.
- **Base Neo4j.** Neo4j compte les écritures comme activité, et l'entretien en fait deux par jour. Une offre gratuite reste sans garantie : si la base s'arrête, le tableau de bord continue avec les mêmes données lues dans les fichiers, et il le signale. Pour la relancer, cliquez sur le bouton de lecture dans la console Aura. Une base restée en pause plus de 30 jours est supprimée ; il faut alors en créer une autre et changer les secrets, et la croisière se recharge toute seule.
- **Après 60 jours sans modification du dépôt**, GitHub arrête l'entretien automatique. Il suffit de le réactiver dans l'onglet **Actions**.

Avant la soutenance, ouvrez le tableau de bord vous-même : il restera éveillé pendant les 12 heures qui suivent la dernière visite.

## Ce qui change en ligne

Tout le monde partage la même base. Les valeurs essayées par un visiteur sont écrites dans une transaction Neo4j, lues par l'optimiseur, puis annulées : ni les données de la base ni les autres visiteurs ne sont touchés. L'effacement, l'enregistrement de plans et les requêtes libres n'existent que sur votre ordinateur (`streamlit run app.py`, projet complet).

Sources, vérifiées le 24 décembre 2026 : [déploiement Streamlit](https://docs.streamlit.io/deploy/streamlit-community-cloud/deploy-your-app/deploy), [veille Streamlit](https://docs.streamlit.io/deploy/streamlit-community-cloud/manage-your-app), [conditions Streamlit](https://streamlit.io/terms-of-use), [activité et pause Aura](https://support.neo4j.com/s/article/16094506528787-Support-resources-and-FAQ-for-Aura-Free-Tier), [tâches planifiées GitHub](https://docs.github.com/en/actions/reference/workflows-and-actions/events-that-trigger-workflows), [GitHub Pages](https://docs.github.com/en/pages/getting-started-with-github-pages/configuring-a-publishing-source-for-your-github-pages-site).
