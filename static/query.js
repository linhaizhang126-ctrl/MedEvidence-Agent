function proposeQuery() {
  const question = document.querySelector("#question").value;
  const dictionary = {"高血压":"hypertension","有氧运动":"aerobic exercise","二型糖尿病":"type 2 diabetes","2型糖尿病":"type 2 diabetes","抗阻训练":"resistance training","血压":"blood pressure","随机对照":"randomized controlled trial"};
  const terms = Object.entries(dictionary).filter(([word]) => question.includes(word)).map(([,term]) => term);
  if (!terms.length) terms.push(...(question.match(/[A-Za-z][A-Za-z0-9-]*/g)||[]).filter(word => !/^(does|in|and|or|the|of|is|to|a)$/i.test(word)));
  if (!terms.length) { alert("未识别主题，请输入英文关键词或直接填写检索式。"); return; }
  document.querySelector("#query").value = [...new Set(terms)].slice(0,12).map(term => '"'+term+'"[Title/Abstract]').join(" AND ");
}
