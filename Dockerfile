# 中信银行标准基础镜像（和同事模板完全一致）
ARG ROOT_CONTAINER=atfm-test.citicbank.com:8083/cabs-docker-test/cabs-redhat:v1-master-20241009105858-1293528585342988288
ARG BASE_CONTAINER=$ROOT_CONTAINER
FROM $BASE_CONTAINER

LABEL maintainer="CITIC AI LAB"
ARG NB_USER="jovyan"
ARG NB_UID="1000"
ARG NB_GID="100"

# 【重要】把构建期 ARG 提升为运行期 ENV。
# ARG 只在「构建阶段」存在；容器运行时能否取到 $NB_USER，取决于基础镜像
# 是否已经把它定义成 ENV（jupyter 系基础镜像通常会）。这里显式 ENV 一次，
# 保证无论基础镜像怎么定义，运行期都能稳定取到 /home/$NB_USER。
ENV NB_USER=${NB_USER}
ENV NB_UID=${NB_UID}

# Fix DL4006（和同事模板一样）
SHELL ["/bin/bash", "-o", "pipefail", "-c"]

USER root

# Enable prompt color（和同事模板一样）
RUN sed -i 's/^#force_color_prompt=yes/force_color_prompt=yes/' /etc/skel/.bashrc

USER $NB_UID
WORKDIR $HOME
ARG PYTHON_VERSION=default
ARG CUDA_VERSION=none

# Setup work directory（和同事模板一样）
RUN fix-permissions /home/$NB_USER

WORKDIR /tmp
USER $NB_UID

# 安装tini和packaging（和同事模板完全一样）
RUN conda install --quiet --yes 'packaging=23.2' 'tini=0.18.0' && \
    conda list tini | grep tini | tr -s ' ' | cut -d '.' -f 1,2 >> $CONDA_DIR/conda-meta/pinned && \
    conda clean --all -y && \
    fix-permissions $CONDA_DIR && \
    fix-permissions /home/$NB_USER

USER root

# 把代码全部复制到工作目录：/home/<user>/work/
ADD . /home/$NB_USER/work/

# requirements.txt 也放一份到 /tmp（和同事模板一样的位置）
ADD ./requirements.txt /tmp/

# 安装编译依赖（和同事模板一样，某些pip包需要）
RUN yum install -y gcc-c++ cmake make

# 升级pip + 安装依赖（和同事模板一样的写法，去掉notebook/jupyter）
RUN pip install --upgrade pip && \
    pip install -r /tmp/requirements.txt && \
    conda clean --all -f -y

# 权限修复（和同事模板一样）
RUN fix-permissions $CONDA_DIR && fix-permissions /home/$NB_USER

# 运行期身份与工作目录（放在 CMD 之前更直观）
USER $NB_UID
WORKDIR /home/$NB_USER/work

# 暴露API端口
EXPOSE 8000

# 标准ENTRYPOINT（和同事模板完全一样，用tini做init进程）
ENTRYPOINT ["tini", "-g", "--"]

# 启动 FastAPI 服务
# 关键点：
#   1) 模块路径必须是 src.api_server:app —— 代码位于 /home/<user>/work/src/ 下，
#      直接写 api_server:app 会 ModuleNotFoundError。
#   2) 用 exec 形式（不带 bash -c），依赖上面的 WORKDIR，避免再展开 $NB_USER。
CMD ["uvicorn", "src.api_server:app", "--host", "0.0.0.0", "--port", "8000"]
