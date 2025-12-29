package main

import (
	"bytes"
	"encoding/json"
	"fmt"
	"io"
	"mime/multipart"
	"net/http"
	"os"
	"path/filepath"
	"runtime"

	"github.com/gin-gonic/gin"
)

// Pythonキャプションサービスの設定
var captionServiceURL = "http://localhost:5000/caption"

func printONNXRuntimeDLLPath() {
	dllName := "onnxruntime.dll"
	if runtime.GOOS == "windows" {
		exePath, _ := os.Executable()
		exeDir := filepath.Dir(exePath)
		dllPath := filepath.Join(exeDir, dllName)
		if _, err := os.Stat(dllPath); err == nil {
			fmt.Println("[INFO] onnxruntime.dll found at:", dllPath)
		} else {
			fmt.Println("[INFO] onnxruntime.dll not found in:", dllPath)
		}
	}
}

func main() {
	printONNXRuntimeDLLPath()
	fmt.Println("[INFO] Pythonキャプションサービスを使用します:", captionServiceURL)

	r := gin.Default()

	// 静的ファイルの配信設定
	r.Static("/assets", "./static/assets")
	r.StaticFile("/", "./static/index.html")
	r.StaticFile("/vite.svg", "./static/vite.svg")

	// /ping エンドポイント
	r.GET("/ping", func(c *gin.Context) {
		c.JSON(200, gin.H{
			"message": "pong",
		})
	})

	// /caption エンドポイント（ファイルアップロード）
	r.POST("/caption", func(c *gin.Context) {
		fmt.Println("[INFO] /caption: リクエスト受信")
		file, err := c.FormFile("file")
		if err != nil {
			fmt.Println("[WARN] ファイルが選択されていません")
			c.JSON(http.StatusBadRequest, gin.H{"error": "ファイルが選択されていません"})
			return
		}
		fmt.Printf("[INFO] アップロードファイル名: %s\n", file.Filename)

		// 画像をメモリに読み込み
		src, err := file.Open()
		if err != nil {
			fmt.Println("[ERROR] ファイル読み込みエラー:", err)
			c.JSON(http.StatusInternalServerError, gin.H{"error": "ファイル読み込みエラー"})
			return
		}
		defer src.Close()

		// ファイル内容を読み込む
		fileBytes, err := io.ReadAll(src)
		if err != nil {
			fmt.Println("[ERROR] ファイル読み込みエラー:", err)
			c.JSON(http.StatusInternalServerError, gin.H{"error": "ファイル読み込みエラー"})
			return
		}

		// Pythonサービスにリクエスト
		fmt.Println("[INFO] Pythonサービスにキャプション生成を依頼...")
		caption, err := callCaptionService(fileBytes, file.Filename)
		if err != nil {
			fmt.Println("[ERROR] キャプション生成エラー:", err)
			c.JSON(http.StatusInternalServerError, gin.H{"error": "キャプション生成エラー: " + err.Error()})
			return
		}

		fmt.Printf("[INFO] 生成されたキャプション: %s\n", caption)
		c.JSON(http.StatusOK, gin.H{
			"filename": file.Filename,
			"caption":  caption,
		})
		fmt.Println("[INFO] /caption: レスポンス送信完了")
	})

	r.Run() // デフォルトで:8080で起動
}

// Pythonキャプションサービスを呼び出す
func callCaptionService(fileBytes []byte, filename string) (string, error) {
	// マルチパートフォームを作成
	var buf bytes.Buffer
	writer := multipart.NewWriter(&buf)

	// ファイルフィールドを追加
	part, err := writer.CreateFormFile("file", filename)
	if err != nil {
		return "", fmt.Errorf("フォーム作成エラー: %v", err)
	}
	_, err = part.Write(fileBytes)
	if err != nil {
		return "", fmt.Errorf("ファイル書き込みエラー: %v", err)
	}

	err = writer.Close()
	if err != nil {
		return "", fmt.Errorf("マルチパートクローズエラー: %v", err)
	}

	// HTTPリクエスト作成
	req, err := http.NewRequest("POST", captionServiceURL, &buf)
	if err != nil {
		return "", fmt.Errorf("リクエスト作成エラー: %v", err)
	}
	req.Header.Set("Content-Type", writer.FormDataContentType())

	// リクエスト送信
	client := &http.Client{}
	resp, err := client.Do(req)
	if err != nil {
		return "", fmt.Errorf("Pythonサービス接続エラー: %v (サービスが起動していることを確認してください: python caption_service.py)", err)
	}
	defer resp.Body.Close()

	// レスポンス読み込み
	body, err := io.ReadAll(resp.Body)
	if err != nil {
		return "", fmt.Errorf("レスポンス読み込みエラー: %v", err)
	}

	if resp.StatusCode != http.StatusOK {
		return "", fmt.Errorf("Pythonサービスエラー (status %d): %s", resp.StatusCode, string(body))
	}

	// JSONパース
	var result struct {
		Caption  string `json:"caption"`
		Filename string `json:"filename"`
		Error    string `json:"error"`
	}
	err = json.Unmarshal(body, &result)
	if err != nil {
		return "", fmt.Errorf("JSONパースエラー: %v", err)
	}

	if result.Error != "" {
		return "", fmt.Errorf("サービスエラー: %s", result.Error)
	}

	return result.Caption, nil
}
