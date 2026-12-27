const stop = new Set(
  "a am an and are as at be by can do for from get has have help how i in is it looking me my need of on or please want schemes scheme support government that the this to with would im apply live living find what which who some about assistance financial seeking".split(
    " ",
  ),
);
const aliases = {
  farming: "farmer",
  farm: "farmer",
  agricultural: "agriculture",
  scholarships: "scholarship",
  studying: "student",
  study: "student",
  woman: "women",
  female: "women",
  children: "child",
  girls: "girl",
  housing: "house",
  businesses: "business",
  disabled: "disability",
  medical: "health",
  elderly: "senior",
  jobs: "job",
  fees: "fee",
  unemployed: "unemployment",
  fishermen: "fisherman",
};
export function words(s) {
  return (s.toLowerCase().match(/[a-z0-9]+/g) || [])
    .filter((w) => !stop.has(w) && w.length > 1)
    .map((w) =>
      Object.hasOwn(aliases, w)
        ? aliases[w]
        : w.length > 4
          ? w.replace(/(?<!s)s$/, "")
          : w,
    );
}
export const states =
  "Andhra Pradesh|Arunachal Pradesh|Assam|Bihar|Chhattisgarh|Goa|Gujarat|Haryana|Himachal Pradesh|Jharkhand|Karnataka|Kerala|Madhya Pradesh|Maharashtra|Manipur|Meghalaya|Mizoram|Nagaland|Odisha|Punjab|Rajasthan|Sikkim|Tamil Nadu|Telangana|Tripura|Uttar Pradesh|Uttarakhand|West Bengal|Andaman and Nicobar Islands|Chandigarh|Dadra and Nagar Haveli and Daman and Diu|Delhi|Jammu and Kashmir|Ladakh|Lakshadweep|Puducherry".split(
    "|",
  );
export function location(s) {
  const t = s
    .replaceAll("&", "and")
    .replace(/Orissa/gi, "Odisha")
    .replace(/Pondicherry/gi, "Puducherry");
  return states.find((x) => new RegExp("\\b" + x + "\\b", "i").test(t));
}
