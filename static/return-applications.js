/* The explicit confirmation button is the sole return write path. */
window.ReturnApplications = Object.freeze({
  async submit(apiBase, payload) {
    if (!payload.confirmed || !payload.reason ||
        !['within_window','unused','packaging_intact'].every(key=>payload[key]===true)) {
      throw new Error('请选择退货原因，并逐项确认退货条件；不满足时请联系人工协助');
    }
    const response=await fetch(`${apiBase}/api/chat/return-applications`,{
      method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(payload)
    });
    const result=await response.json().catch(()=>({}));
    if(!response.ok)throw new Error(typeof result.detail==='string'?result.detail:'退货申请未提交，请稍后重试');
    if(result.status!=='submitted'||!result.application_no)throw new Error('未能确认申请结果，请重试核实');
    return result;
  }
});
