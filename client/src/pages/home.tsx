import { useState, useRef, useCallback } from 'react';
import { CloudUpload, X, RefreshCw, CheckCircle2, AlertTriangle, ArrowRight, Sparkles, Image as ImageIcon } from 'lucide-react';
import { Button } from '@/components/ui/button';
import { Card, CardContent, CardHeader, CardTitle } from '@/components/ui/card';
import { Progress } from '@/components/ui/progress';
import { useToast } from '@/hooks/use-toast';
import { apiService } from '@/services/api';
import type { PredictionResponse } from '@shared/schema';

const ALLOWED_FILE_TYPES = {
  'image/jpeg': ['.jpg', '.jpeg'],
  'image/png': ['.png'],
};

const ALLOWED_EXTENSIONS = ['.jpg', '.jpeg', '.png'];
const MAX_FILE_SIZE = 10 * 1024 * 1024; // 10MB

export default function Home() {
  const [file, setFile] = useState<File | null>(null);
  const [preview, setPreview] = useState<string | null>(null);
  const [isProcessing, setIsProcessing] = useState(false);
  const [result, setResult] = useState<PredictionResponse | null>(null);
  const [showRawJson, setShowRawJson] = useState(false);
  const [isDragging, setIsDragging] = useState(false);
  const fileInputRef = useRef<HTMLInputElement>(null);
  const { toast } = useToast();

  const validateFile = (file: File): boolean => {
    // Check file size
    if (file.size > MAX_FILE_SIZE) {
      toast({
        variant: "destructive",
        title: "File too large",
        description: "Maximum file size is 10MB",
      });
      return false;
    }

    // Check file type
    const fileExtension = '.' + file.name.split('.').pop()?.toLowerCase();
    if (!ALLOWED_EXTENSIONS.includes(fileExtension)) {
      toast({
        variant: "destructive",
        title: "Invalid file type",
        description: "Please upload a JPG or PNG image",
      });
      return false;
    }

    return true;
  };

  const handleFileSelect = useCallback((selectedFile: File) => {
    if (!validateFile(selectedFile)) {
      return;
    }

    setFile(selectedFile);
    setResult(null);
    setShowRawJson(false);

    // Create preview
    const reader = new FileReader();
    reader.onloadend = () => {
      setPreview(reader.result as string);
    };
    reader.readAsDataURL(selectedFile);
  }, []);

  const handleDragOver = useCallback((e: React.DragEvent) => {
    e.preventDefault();
    e.stopPropagation();
    setIsDragging(true);
  }, []);

  const handleDragLeave = useCallback((e: React.DragEvent) => {
    e.preventDefault();
    e.stopPropagation();
    setIsDragging(false);
  }, []);

  const handleDrop = useCallback((e: React.DragEvent) => {
    e.preventDefault();
    e.stopPropagation();
    setIsDragging(false);

    const droppedFile = e.dataTransfer.files[0];
    if (droppedFile) {
      handleFileSelect(droppedFile);
    }
  }, [handleFileSelect]);

  const handleFileInputChange = useCallback((e: React.ChangeEvent<HTMLInputElement>) => {
    const selectedFile = e.target.files?.[0];
    if (selectedFile) {
      handleFileSelect(selectedFile);
    }
  }, [handleFileSelect]);

  const handleBrowseClick = () => {
    fileInputRef.current?.click();
  };

  const handleRemoveFile = () => {
    setFile(null);
    setPreview(null);
    setResult(null);
    setShowRawJson(false);
    if (fileInputRef.current) {
      fileInputRef.current.value = '';
    }
  };

  const handleProcess = async () => {
    if (!file) return;

    setIsProcessing(true);
    setResult(null);

    try {
      const prediction = await apiService.predictAction(file);
      setResult(prediction);
      toast({
        title: "Processing complete",
        description: "Action recognition completed for all models",
      });
    } catch (error) {
      toast({
        variant: "destructive",
        title: "Processing failed",
        description: error instanceof Error ? error.message : "Failed to process file",
      });
    } finally {
      setIsProcessing(false);
    }
  };

  const formatFileSize = (bytes: number): string => {
    if (bytes < 1024) return bytes + ' B';
    if (bytes < 1024 * 1024) return (bytes / 1024).toFixed(1) + ' KB';
    return (bytes / (1024 * 1024)).toFixed(1) + ' MB';
  };

  const getFileType = (file: File): string => {
    return 'Image';
  };

  return (
    <div className="h-screen flex flex-col bg-gradient-to-br from-slate-50 via-blue-50 to-indigo-100 dark:from-slate-950 dark:via-slate-900 dark:to-slate-800 overflow-hidden">
      {/* Animated Background Pattern */}
      <div className="fixed inset-0 overflow-hidden pointer-events-none">
        <div className="absolute -top-40 -right-40 w-80 h-80 bg-purple-300 rounded-full mix-blend-multiply filter blur-xl opacity-20 animate-blob"></div>
        <div className="absolute -bottom-40 -left-40 w-80 h-80 bg-blue-300 rounded-full mix-blend-multiply filter blur-xl opacity-20 animate-blob animation-delay-2000"></div>
        <div className="absolute top-40 left-40 w-80 h-80 bg-pink-300 rounded-full mix-blend-multiply filter blur-xl opacity-20 animate-blob animation-delay-4000"></div>
      </div>

      {/* Header */}
      <header className="relative border-b border-white/20 backdrop-blur-sm bg-white/30 dark:bg-slate-900/30 flex-shrink-0">
        <div className="max-w-7xl mx-auto px-4 py-2">
          <div className="flex items-center justify-between">
            <div className="flex items-center gap-2">
              <div className="p-1.5 bg-gradient-to-br from-blue-500 to-purple-600 rounded-lg shadow-lg">
                <Sparkles className="w-5 h-5 text-white" />
              </div>
              <div>
                <h1 className="text-base font-bold bg-gradient-to-r from-blue-600 to-purple-600 dark:from-blue-400 dark:to-purple-400 bg-clip-text text-transparent">
                  Action Recognition AI
                </h1>
              </div>
            </div>
          </div>
        </div>
      </header>

      <div className="relative flex-1 overflow-auto">
        <div className="max-w-7xl mx-auto px-4 py-4 h-full">
          {/* Main Content */}
          <div className="h-full flex items-center">
            {/* Upload Zone */}
            {!file && (
              <Card className="relative overflow-hidden border-2 border-dashed hover:border-primary/50 transition-all duration-300 shadow-xl backdrop-blur-sm bg-white/80 dark:bg-slate-900/80 w-full">
                <CardContent
                  className={`
                    p-12
                    flex flex-col items-center justify-center
                    transition-all duration-200
                    ${isDragging
                      ? 'bg-primary/10 scale-[0.98]'
                      : 'hover:bg-gradient-to-br hover:from-blue-50/50 hover:to-purple-50/50 dark:hover:from-blue-950/20 dark:hover:to-purple-950/20'
                    }
                  `}
                  onDragOver={handleDragOver}
                  onDragLeave={handleDragLeave}
                  onDrop={handleDrop}
                  data-testid="upload-zone"
                >
                  <div className="relative">
                    <div className="absolute inset-0 bg-gradient-to-r from-blue-400 to-purple-500 rounded-full blur-2xl opacity-20 animate-pulse"></div>
                    <div className="relative p-6 bg-gradient-to-br from-blue-500 to-purple-600 rounded-3xl shadow-2xl">
                      <CloudUpload className="w-20 h-20 text-white" />
                    </div>
                  </div>

                  <h3 className="text-2xl md:text-3xl font-bold text-foreground mt-8 mb-3">
                    Drop your image here
                  </h3>
                  <p className="text-base text-muted-foreground mb-8">
                    or click to browse
                  </p>

                  <Button
                    variant="default"
                    size="lg"
                    onClick={handleBrowseClick}
                    className="px-10 py-7 text-lg font-semibold shadow-xl hover:shadow-2xl transition-all bg-gradient-to-r from-blue-600 to-purple-600 hover:from-blue-700 hover:to-purple-700"
                    data-testid="button-browse"
                  >
                    <ImageIcon className="w-5 h-5 mr-2" />
                    Choose Image
                  </Button>
                  <div className="mt-8 flex flex-col items-center gap-2">
                    <p className="text-sm text-muted-foreground">
                      Supported formats: <span className="font-semibold text-foreground">JPG, PNG</span>
                    </p>
                    <p className="text-xs text-muted-foreground">
                      Maximum size: 10MB
                    </p>
                  </div>

                  <input
                    ref={fileInputRef}
                    type="file"
                    accept={Object.keys(ALLOWED_FILE_TYPES).join(',')}
                    onChange={handleFileInputChange}
                    className="hidden"
                    data-testid="input-file"
                  />
                </CardContent>
              </Card>
            )}

            {/* File Preview */}
            {file && preview && !result && (
              <Card className="shadow-2xl backdrop-blur-sm bg-white/80 dark:bg-slate-900/80 border-2 w-full" data-testid="card-preview">
                <CardContent className="p-4">
                  <div className="grid grid-cols-2 gap-4 items-center">
                    {/* Image Preview */}
                    <div className="flex items-center justify-center">
                      <img
                        src={preview}
                        alt="Preview"
                        className="w-full h-auto max-h-[calc(100vh-250px)] rounded-xl object-contain border-2 border-border shadow-lg"
                        data-testid="img-preview"
                      />
                    </div>

                    <div className="flex flex-col gap-4">
                      {/* File Info */}
                      <div className="flex items-center justify-between gap-4 p-4 bg-muted/50 rounded-xl">
                        <div className="min-w-0 flex-1">
                          <p className="font-semibold text-base text-foreground truncate" data-testid="text-filename">
                            {file.name}
                          </p>
                          <p className="text-sm text-muted-foreground mt-1" data-testid="text-fileinfo">
                            {formatFileSize(file.size)}
                          </p>
                        </div>
                        <Button
                          variant="ghost"
                          size="icon"
                          onClick={handleRemoveFile}
                          className="flex-shrink-0 hover:bg-destructive/10 hover:text-destructive rounded-xl"
                          aria-label="Remove file"
                          data-testid="button-remove"
                        >
                          <X className="w-5 h-5" />
                        </Button>
                      </div>

                      {/* Process Button */}
                      <div className="flex justify-center">
                        <Button
                          onClick={handleProcess}
                          disabled={isProcessing}
                          className="px-10 py-6 text-base font-bold shadow-xl hover:shadow-2xl transition-all bg-gradient-to-r from-blue-600 to-purple-600 hover:from-blue-700 hover:to-purple-700"
                          size="lg"
                          data-testid="button-process"
                        >
                          {isProcessing ? (
                            <>
                              <RefreshCw className="w-5 h-5 mr-2 animate-spin" />
                              Analyzing...
                            </>
                          ) : (
                            <>
                              <Sparkles className="w-5 h-5 mr-2" />
                              Analyze Action
                              <ArrowRight className="w-5 h-5 ml-2" />
                            </>
                          )}
                        </Button>
                      </div>
                    </div>
                  </div>
                </CardContent>
              </Card>
            )}

            {/* Loading State Overlay */}
            {isProcessing && (
              <Card className="shadow-2xl border-primary/30 backdrop-blur-sm bg-white/80 dark:bg-slate-900/80 w-full" data-testid="card-loading">
                <CardContent className="p-12">
                  <div className="flex flex-col items-center justify-center text-center">
                    <div className="relative">
                      <div className="absolute inset-0 bg-gradient-to-r from-blue-500 to-purple-500 rounded-full blur-3xl opacity-30 animate-pulse"></div>
                      <RefreshCw className="w-16 h-16 text-primary animate-spin relative z-10" />
                    </div>
                    <p className="text-lg font-bold text-foreground mt-6">
                      Analyzing action patterns...
                    </p>
                    <p className="text-sm text-muted-foreground mt-2">
                      AI is processing your image
                    </p>
                  </div>
                </CardContent>
              </Card>
            )}

            {/* Results Display */}
            {result && !isProcessing && (
              <div className="w-full h-full" data-testid="section-results">
                {/* Two Column Layout */}
                <div className="grid grid-cols-2 gap-4 h-full">
                  {/* Left Column: Processed Image */}
                  {result.image && (
                    <Card className="overflow-hidden shadow-2xl border-2 border-primary/30 backdrop-blur-sm bg-white/80 dark:bg-slate-900/80 flex flex-col">
                      <CardHeader className="bg-gradient-to-r from-blue-500/10 to-purple-500/10 border-b py-2 flex-shrink-0">
                        <CardTitle className="flex items-center gap-2 text-sm">
                          <ImageIcon className="w-4 h-4 text-primary" />
                          Processed Image
                        </CardTitle>
                      </CardHeader>
                      <CardContent className="p-3 flex-1 flex items-center justify-center overflow-hidden">
                        <div className="relative rounded-xl overflow-hidden bg-gradient-to-br from-slate-50 to-slate-100 dark:from-slate-800 dark:to-slate-900 w-full h-full flex items-center justify-center">
                          <img
                            src={result.image}
                            alt="Processed image result"
                            className="max-w-full max-h-full object-contain"
                            data-testid="img-processed"
                          />
                        </div>
                      </CardContent>
                    </Card>
                  )}

                  {/* Right Column: Detection Results, Original Image & Actions */}
                  <div className="flex flex-col gap-3 overflow-auto">
                    {/* Detection Results */}
                    <Card className="shadow-2xl border-2 border-primary/30 backdrop-blur-sm bg-white/80 dark:bg-slate-900/80 flex-shrink-0">
                      <CardHeader className="bg-gradient-to-r from-blue-500/10 to-purple-500/10 border-b py-2">
                        <CardTitle className="flex items-center gap-2 text-sm">
                          <CheckCircle2 className="w-4 h-4 text-green-500" />
                          Model Predictions
                        </CardTitle>
                      </CardHeader>
                      <CardContent className="p-4">
                        <div className="grid grid-cols-1 gap-4">
                          {/* EfficientNet Results */}
                          <div className="space-y-2">
                            <label className="text-xs font-bold uppercase tracking-wider text-blue-600">
                              EfficientNet V2-S
                            </label>
                            <div className="p-3 bg-gradient-to-br from-blue-500/20 to-blue-600/20 rounded-xl border-2 border-blue-500/30 shadow-lg">
                              {"error" in result.predictions.efficientnet ? (
                                <p className="text-sm text-red-500 font-medium">
                                  Error: {result.predictions.efficientnet.error}
                                </p>
                              ) : (
                                <>
                                  <p className="text-lg font-bold text-blue-600 dark:text-blue-400 capitalize">
                                    {result.predictions.efficientnet.class}
                                  </p>
                                  <div className="flex items-center gap-2 mt-2">
                                    <Progress
                                      value={result.predictions.efficientnet.confidence * 100}
                                      className="h-2 flex-1 bg-blue-100 dark:bg-blue-950"
                                    />
                                    <span className="text-xs font-medium text-blue-600">
                                      {(result.predictions.efficientnet.confidence * 100).toFixed(1)}%
                                    </span>
                                  </div>
                                </>
                              )}
                            </div>
                          </div>

                          {/* RegNet Results */}
                          <div className="space-y-2">
                            <label className="text-xs font-bold uppercase tracking-wider text-green-600">
                              RegNet Y-400MF
                            </label>
                            <div className="p-3 bg-gradient-to-br from-green-500/20 to-green-600/20 rounded-xl border-2 border-green-500/30 shadow-lg">
                              {"error" in result.predictions.regnet ? (
                                <p className="text-sm text-red-500 font-medium">
                                  Error: {result.predictions.regnet.error}
                                </p>
                              ) : (
                                <>
                                  <p className="text-lg font-bold text-green-600 dark:text-green-400 capitalize">
                                    {result.predictions.regnet.class}
                                  </p>
                                  <div className="flex items-center gap-2 mt-2">
                                    <Progress
                                      value={result.predictions.regnet.confidence * 100}
                                      className="h-2 flex-1 bg-green-100 dark:bg-green-950"
                                    />
                                    <span className="text-xs font-medium text-green-600">
                                      {(result.predictions.regnet.confidence * 100).toFixed(1)}%
                                    </span>
                                  </div>
                                </>
                              )}
                            </div>
                          </div>

                          {/* ConvNeXtV2 Results */}
                          <div className="space-y-2">
                            <label className="text-xs font-bold uppercase tracking-wider text-purple-600">
                              ConvNeXt V2-Nano
                            </label>
                            <div className="p-3 bg-gradient-to-br from-purple-500/20 to-purple-600/20 rounded-xl border-2 border-purple-500/30 shadow-lg">
                              {"error" in result.predictions.convnextv2 ? (
                                <p className="text-sm text-red-500 font-medium">
                                  Error: {result.predictions.convnextv2.error}
                                </p>
                              ) : (
                                <>
                                  <p className="text-lg font-bold text-purple-600 dark:text-purple-400 capitalize">
                                    {result.predictions.convnextv2.class}
                                  </p>
                                  <div className="flex items-center gap-2 mt-2">
                                    <Progress
                                      value={result.predictions.convnextv2.confidence * 100}
                                      className="h-2 flex-1 bg-purple-100 dark:bg-purple-950"
                                    />
                                    <span className="text-xs font-medium text-purple-600">
                                      {(result.predictions.convnextv2.confidence * 100).toFixed(1)}%
                                    </span>
                                  </div>
                                </>
                              )}
                            </div>
                          </div>
                        </div>

                        {/* Raw JSON Toggle */}
                        <div className="mt-4 pt-3 border-t border-border">
                          <Button
                            variant="outline"
                            onClick={() => setShowRawJson(!showRawJson)}
                            className="text-xs rounded-lg h-8"
                            data-testid="button-toggle-json"
                          >
                            {showRawJson ? 'Hide' : 'Show'} Raw JSON
                          </Button>
                          {showRawJson && (
                            <pre className="mt-2 p-2 bg-slate-100 dark:bg-slate-800 rounded-lg text-xs overflow-auto border border-border max-h-32" data-testid="text-raw-json">
                              <code>{JSON.stringify(result, null, 2)}</code>
                            </pre>
                          )}
                        </div>
                      </CardContent>
                    </Card>

                    {/* Original File Preview */}
                    {file && preview && (
                      <Card className="shadow-xl backdrop-blur-sm bg-white/80 dark:bg-slate-900/80 flex-shrink-0">
                        <CardHeader className="py-2">
                          <CardTitle className="text-sm">Original Image</CardTitle>
                        </CardHeader>
                        <CardContent className="p-3">
                          <div className="flex gap-3 items-center">
                            <div className="flex-shrink-0">
                              <img
                                src={preview}
                                alt="Original uploaded file"
                                className="w-20 h-20 rounded-lg object-cover border-2 border-border shadow-lg"
                                data-testid="img-result-preview"
                              />
                            </div>
                            <div className="flex-1 min-w-0">
                              <p className="font-semibold text-sm text-foreground mb-1 truncate">{file.name}</p>
                              <p className="text-xs text-muted-foreground">
                                {formatFileSize(file.size)}
                              </p>
                            </div>
                          </div>
                        </CardContent>
                      </Card>
                    )}

                    {/* Reset Button */}
                    <div className="flex justify-center py-2">
                      <Button
                        variant="outline"
                        size="default"
                        onClick={handleRemoveFile}
                        className="gap-2 px-6 py-2 shadow-lg hover:shadow-xl transition-all rounded-lg border-2 text-sm h-9"
                        data-testid="button-reset"
                      >
                        <RefreshCw className="w-4 h-4" />
                        Upload Another
                      </Button>
                    </div>
                  </div>
                </div>
              </div>
            )}
          </div>
        </div>
      </div>
    </div>
  );
}
