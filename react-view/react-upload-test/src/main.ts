import './style.css';
import axios from 'axios';

document.querySelector<HTMLDivElement>('#app')!.innerHTML = `
  <div>
    <h1>画像アップロードテスト</h1>
    <form id="uploadForm">
      <input type="file" id="fileInput" accept="image/*" />
      <button type="submit">アップロード</button>
    </form>
    <div id="result"></div>
  </div>
`;

const uploadForm = document.getElementById('uploadForm') as HTMLFormElement;
const fileInput = document.getElementById('fileInput') as HTMLInputElement;
const resultDiv = document.getElementById('result') as HTMLDivElement;

uploadForm.addEventListener('submit', async e => {
  e.preventDefault();
  if (!fileInput.files || fileInput.files.length === 0) {
    resultDiv.textContent = 'ファイルを選択してください。';
    return;
  }
  const file = fileInput.files[0];
  const formData = new FormData();
  formData.append('file', file);

  resultDiv.textContent = 'アップロード中...';
  try {
    const response = await axios.post('/caption', formData, {
      headers: { 'Content-Type': 'multipart/form-data' },
    });
    const caption = response.data.caption || '(captionなし)';
    resultDiv.innerHTML = `<b>ファイル名:</b> ${file.name}<br/><b>Caption:</b> ${caption}`;
  } catch (err: any) {
    resultDiv.textContent = 'アップロード失敗: ' + (err?.response?.data?.message || err.message);
  }
});
