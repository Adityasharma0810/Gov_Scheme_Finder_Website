// Codes supported by sarvam-translate:v1. Keep option values independent of UI text.
export const languages = {
  "en-IN": "English",
  "hi-IN": "हिन्दी",
  "mr-IN": "मराठी",
  "ta-IN": "தமிழ்",
  "te-IN": "తెలుగు",
  "bn-IN": "বাংলা",
  "gu-IN": "ગુજરાતી",
  "kn-IN": "ಕನ್ನಡ",
  "ml-IN": "മലയാളം",
  "pa-IN": "ਪੰਜਾਬੀ",
  "od-IN": "ଓଡ଼ିଆ",
  "ur-IN": "اردو",
  "as-IN": "অসমীয়া",
  "brx-IN": "बड़ो",
  "doi-IN": "डोगरी",
  "kok-IN": "कोंकणी",
  "ks-IN": "کٲشُر",
  "mai-IN": "मैथिली",
  "mni-IN": "মণিপুরী",
  "ne-IN": "नेपाली",
  "sa-IN": "संस्कृतम्",
  "sat-IN": "ᱥᱟᱱᱛᱟᱲᱤ",
  "sd-IN": "سنڌي",
};
export const english = "en-IN";
export const supported = (code) =>
  typeof code === "string" && Object.hasOwn(languages, code);
