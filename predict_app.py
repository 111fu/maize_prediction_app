import streamlit as st
import joblib
import pandas as pd
import io


# 核心预测类
class DynamicMaizePredictor:
    def __init__(self, model_source):
        # model_source 可以是文件路径字符串，也可以是 Streamlit 上传的文件对象 (BytesIO)
        self.stage_models = joblib.load(model_source)
        self.available_stages = list(self.stage_models.keys())

    def get_required_variables(self, stage):
        return self.stage_models[stage]['required_features']

    def predict(self, stage, input_data):
        required_features = self.get_required_variables(stage)
        model = self.stage_models[stage]['model']
        df_input = pd.DataFrame([input_data])[required_features]
        return model.predict(df_input)[0]


def main():
    st.set_page_config(page_title="夏玉米产量预测系统", page_icon="🌽")
    st.title("🌽 夏玉米滚动产量预测系统")

    # --- 侧边栏：模型来源设置 ---
    st.sidebar.header("📁 模型管理")

    # 选项：使用默认模型 或 上传新模型
    model_option = st.sidebar.radio("选择模型来源:", ["使用系统默认模型", "上传新模型 (.joblib)"])

    predictor = None

    if model_option == "使用系统默认模型":
        try:
            predictor = DynamicMaizePredictor('dynamic_rolling_models.joblib')
            st.sidebar.success("✅ 已加载本地默认模型")
        except:
            st.sidebar.warning("⚠️ 未找到本地默认模型文件，请切换到上传模式。")

    else:
        uploaded_file = st.sidebar.file_uploader("上传 .joblib 模型文件", type="joblib")
        if uploaded_file is not None:
            try:
                predictor = DynamicMaizePredictor(uploaded_file)
                st.sidebar.success("✅ 外部模型加载成功")
            except Exception as e:
                st.sidebar.error(f"❌ 模型解析失败: {e}")

    # --- 预测逻辑 (仅在模型加载成功后显示) ---
    if predictor:
        selected_stage = st.sidebar.selectbox("选择发育阶段:", predictor.available_stages)
        st.write(f"### 当前阶段: **{selected_stage}**")

        required_vars = predictor.get_required_variables(selected_stage)

        with st.form("prediction_form"):
            cols = st.columns(2)
            input_data = {}
            for i, var_name in enumerate(required_vars):
                col = cols[i % 2]
                input_data[var_name] = col.number_input(f"{var_name}:", value=0.0)

            submitted = st.form_submit_button("🚀 开始预测")
            if submitted:
                result = predictor.predict(selected_stage, input_data)
                st.metric(label="预测产量 (kg/hm²)", value=f"{result:.2f}")
    else:
        st.info("请在左侧侧边栏加载或上传模型文件以开始。")


if __name__ == "__main__":
    main()